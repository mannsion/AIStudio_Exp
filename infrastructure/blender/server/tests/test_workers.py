"""Pool tests that run without Blender: `python3 -m unittest discover -s server/tests` from infrastructure/blender."""

from multiprocessing.connection import Client
from threading import Thread
import os
import sys
import tempfile
import textwrap
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from server.jobs import JobStore
from server.workers import RecyclePolicy, WorkerPool, default_worker_count, pack, release, unpack

try:
    import numpy
except ImportError:
    numpy = None


class WorkerCountTests(unittest.TestCase):
    def test_default_follows_cpu_count(self):
        self.assertEqual(default_worker_count({}, 4), 1)
        self.assertEqual(default_worker_count({}, 32), 4)

    def test_env_wins_and_is_clamped(self):
        self.assertEqual(default_worker_count({"BLENDER_WORKERS": "3"}, 64), 3)
        self.assertEqual(default_worker_count({"BLENDER_WORKERS": "0"}, 64), 1)
        self.assertEqual(default_worker_count({"BLENDER_WORKERS": "x"}, 16), 2)
        self.assertEqual(default_worker_count({"BLENDER_DEVICE": "GPU-1179b036-b9cd-450b-87a6-5c11aa70c6e5"}, 32), 1)
        self.assertEqual(default_worker_count({"BLENDER_DEVICE": "cpu"}, 32), 4)


class RecycleTests(unittest.TestCase):
    def test_job_count(self):
        policy = RecyclePolicy(max_jobs=2, max_rss_bytes=0)
        policy.record(1)
        self.assertFalse(policy.should_recycle())
        policy.record(1)
        self.assertTrue(policy.should_recycle())
        policy.reset()
        self.assertFalse(policy.should_recycle())

    def test_rss(self):
        policy = RecyclePolicy(max_jobs=0, max_rss_bytes=100)
        policy.record(100)
        self.assertFalse(policy.should_recycle())
        policy.record(101)
        self.assertTrue(policy.should_recycle())

    def test_env(self):
        policy = RecyclePolicy.from_env({"BLENDER_WORKER_MAX_JOBS": "7", "BLENDER_WORKER_MAX_RSS_MB": "2"})
        self.assertEqual((policy.max_jobs, policy.max_rss_bytes), (7, 2 * 1024 * 1024))


@unittest.skipIf(numpy is None, "numpy is not installed")
class SharedMemoryTests(unittest.TestCase):
    def test_round_trip_and_unlink(self):
        array = numpy.arange(24, dtype="float32").reshape(2, 3, 4)
        created = []
        message = pack({"a": [array], "n": 3}, created)
        self.assertEqual(message["n"], 3)
        self.assertEqual(message["a"][0]["shape"], [2, 3, 4])
        restored = unpack(message)
        self.assertTrue(numpy.array_equal(restored["a"][0], array))
        self.assertEqual(restored["a"][0].dtype, array.dtype)
        name = created[0].name
        release(created)
        from multiprocessing import shared_memory
        with self.assertRaises(FileNotFoundError):
            shared_memory.SharedMemory(name=name)


FAKE_WORKER = textwrap.dedent("""
    import os, sys, time
    from multiprocessing.connection import Client
    c = Client(os.environ["BLENDER_WORKER_SOCKET"], family="AF_UNIX", authkey=bytes.fromhex(os.environ["BLENDER_WORKER_KEY"]))
    c.send({"op": "ready"})
    while True:
        try:
            m = c.recv()
        except EOFError:
            break
        if m["op"] != "run":
            break
        tool = m["tool"]
        if tool == "crash":
            os._exit(3)
        if tool == "hang":
            time.sleep(60)
        c.send({"op": "progress", "fraction": 0.5, "message": "half"})
        c.send({"op": "done", "result": {"pid": os.getpid(), "args": m["arguments"]}, "rss": 1})
""")


class PoolTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp(prefix="pb-pool-test-")
        script = os.path.join(self.folder, "fake.py")
        with open(script, "w") as handle:
            handle.write(FAKE_WORKER)
        self.store = JobStore()
        os.environ["BLENDER_WORKER_MAX_JOBS"] = "2"
        self.pool = WorkerPool(self.store, 2, [sys.executable, script], os.path.join(self.folder, "sock"))
        self.pool.start()

    def tearDown(self):
        self.store.shutdown()
        self.pool.stop()
        os.environ.pop("BLENDER_WORKER_MAX_JOBS", None)

    def wait(self, job_id, timeout=20):
        import time
        end = time.time() + timeout
        while time.time() < end:
            job = self.store.get(job_id)
            if job["state"] in ("succeeded", "failed", "cancelled"):
                return job
            time.sleep(0.05)
        self.fail("job did not finish")

    def submit(self, tool):
        return self.store.submit(tool, {"x": 1}, self.folder)["id"]

    def test_runs_and_recycles_after_k_jobs(self):
        pids = []
        for _ in range(5):  # two workers of two jobs each cannot serve five: one of them was replaced
            job = self.wait(self.submit("ok"))
            self.assertEqual(job["state"], "succeeded")
            self.assertEqual(job["result"]["args"], {"x": 1})
            pids.append(job["result"]["pid"])
        self.assertGreaterEqual(len(set(pids)), 3)

    def test_crash_fails_only_that_job_and_worker_is_replaced(self):
        self.assertEqual(self.wait(self.submit("crash"))["state"], "failed")
        self.assertEqual(self.wait(self.submit("ok"))["state"], "succeeded")

    def test_cancel_kills_the_worker(self):
        job_id = self.submit("hang")
        import time
        while self.store.get(job_id)["state"] == "queued":
            time.sleep(0.05)
        time.sleep(0.3)
        self.store.cancel(job_id)
        self.assertEqual(self.wait(job_id)["state"], "cancelled")
        self.assertEqual(self.wait(self.submit("ok"))["state"], "succeeded")

    def test_two_jobs_run_side_by_side(self):
        first, second = self.submit("hang"), self.submit("hang")
        import time
        time.sleep(1.5)
        self.assertEqual(self.store.health()["active_jobs"], 2)
        self.store.cancel(first)
        self.store.cancel(second)
        self.wait(first)
        self.wait(second)


if __name__ == "__main__":
    unittest.main()
