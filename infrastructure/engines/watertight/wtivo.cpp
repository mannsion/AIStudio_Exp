// WTiVo's method on Linux. WTiVo's Python runner is published (Apache-2.0, wtivo.py), its native parts ship as Windows binaries with no source.
// This is those parts written from what the runner asks of them, step for step:
//   1. thick: a sparse OpenVDB unsigned distance field of the mesh, 3 voxels wide
//   2. proxy points: QEF anchors of the contour at iso 1 voxel, feature-weighted down to the point budget
//   3. CGAL's parallel Delaunay tetrahedralization of the points
//   4. labels: a tet whose centroid lies inside the thick shell is solid
//   5. CelloCut's cell cut: minimum cut between the shell and the hull, a face costing its area, (1 + lambda_fill) times that between two free tets
//   6. thin: the cut surface as a signed OpenVDB level set, contoured at iso 0 with QEF anchors, one vertex per surface patch of a cell, so the result is closed and manifold by construction
// Everything runs in voxel units on one uniform grid over the largest span, so a voxel is a cube and detail is the same in every direction.
// `wtivo decimate` is the edge-collapse step after it (Garland-Heckbert, CGAL), which keeps a closed mesh closed.
#include <openvdb/openvdb.h>
#include <openvdb/tools/Interpolation.h>
#include <openvdb/tools/MeshToVolume.h>
#include <openvdb/tree/LeafManager.h>

#include <CGAL/Delaunay_triangulation_3.h>
#include <CGAL/Delaunay_triangulation_cell_base_3.h>
#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Surface_mesh.h>
#include <CGAL/Surface_mesh_simplification/Policies/Edge_collapse/Bounded_normal_change_placement.h>
#include <CGAL/Surface_mesh_simplification/Policies/Edge_collapse/Edge_count_stop_predicate.h>
#include <CGAL/Surface_mesh_simplification/Policies/Edge_collapse/GarlandHeckbert_plane_policies.h>
#include <CGAL/Surface_mesh_simplification/edge_collapse.h>
#include <CGAL/Triangulation_cell_base_with_info_3.h>
#include <CGAL/Triangulation_vertex_base_with_info_3.h>

#include <oneapi/tbb/enumerable_thread_specific.h>
#include <oneapi/tbb/global_control.h>
#include <oneapi/tbb/parallel_for.h>
#include <oneapi/tbb/parallel_sort.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <string>
#include <vector>

#include <maxflow.cpp>
namespace maxflow { template class Graph<int64_t, int64_t, int64_t>; }

using openvdb::Coord;
using openvdb::FloatGrid;
using openvdb::FloatTree;
using openvdb::Int32Tree;
using openvdb::Vec3I;
using openvdb::Vec3s;
using openvdb::Vec4I;

typedef openvdb::tree::ValueAccessor<const FloatTree> FloatReader;
typedef openvdb::tree::ValueAccessor<const Int32Tree> IntReader;
typedef openvdb::tree::ValueAccessor<Int32Tree> IntWriter;

typedef CGAL::Exact_predicates_inexact_constructions_kernel K;
typedef CGAL::Triangulation_vertex_base_with_info_3<int32_t, K> Vb;
typedef CGAL::Triangulation_cell_base_with_info_3<uint32_t, K, CGAL::Delaunay_triangulation_cell_base_3<K>> Cb;
typedef CGAL::Triangulation_data_structure_3<Vb, Cb, CGAL::Parallel_tag> Tds;
typedef CGAL::Delaunay_triangulation_3<K, Tds> Delaunay;
typedef maxflow::Graph<int64_t, int64_t, int64_t> FlowGraph;

static std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
static double seconds() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(); }
static void stage(const char *name, int value, int max) {
  printf("@@{\"stage\": \"%s\", \"value\": %d, \"max\": %d}\n[%.1fs] %s\n", name, value, max, seconds(), name);
  fflush(stdout);
}

template <class T> static std::vector<T> readAll(const std::string &path) {
  FILE *f = fopen(path.c_str(), "rb");
  if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(2); }
  fseek(f, 0, SEEK_END);
  long bytes = ftell(f);
  fseek(f, 0, SEEK_SET);
  std::vector<T> out(bytes / sizeof(T));
  if (fread(out.data(), sizeof(T), out.size(), f) != out.size()) { fprintf(stderr, "short read %s\n", path.c_str()); exit(2); }
  fclose(f);
  return out;
}
template <class T> static void writeAll(const std::string &path, const T *data, size_t count) {
  FILE *f = fopen(path.c_str(), "wb");
  if (!f || fwrite(data, sizeof(T), count, f) != count) { fprintf(stderr, "cannot write %s\n", path.c_str()); exit(2); }
  fclose(f);
}

// ---- One cube's surface patches. A corner c sits at (c&1, c>>1&1, c>>2&1). Edges: x edges 0..3, y edges 4..7, z edges 8..11, each numbered by its two fixed coordinates.
// On a face with two crossing edges those two are joined; with four (the ambiguous case) the inside corners stay connected, the same rule on both sides of the face.
// Joined edges form cycles, and each cycle is one vertex of the mesh, which is what makes the contour a closed 2-manifold (Nielson's dual marching cubes).
struct Cube {
  int8_t patches[256];
  int8_t edgePatch[256][12];
  int edgeCorners[12][2];
  Cube() {
    int e = 0;
    for (int b = 0; b < 2; b++) for (int a = 0; a < 2; a++) { edgeCorners[e][0] = a * 2 + b * 4; edgeCorners[e][1] = 1 + a * 2 + b * 4; e++; }
    for (int b = 0; b < 2; b++) for (int a = 0; a < 2; a++) { edgeCorners[e][0] = a + b * 4; edgeCorners[e][1] = a + 2 + b * 4; e++; }
    for (int b = 0; b < 2; b++) for (int a = 0; a < 2; a++) { edgeCorners[e][0] = a + b * 2; edgeCorners[e][1] = a + b * 2 + 4; e++; }
    std::map<std::pair<int, int>, int> byCorners;
    for (int i = 0; i < 12; i++) {
      byCorners[{edgeCorners[i][0], edgeCorners[i][1]}] = i;
      byCorners[{edgeCorners[i][1], edgeCorners[i][0]}] = i;
    }
    const int faces[6][4] = {{0, 2, 6, 4}, {1, 3, 7, 5}, {0, 1, 5, 4}, {2, 3, 7, 6}, {0, 1, 3, 2}, {4, 5, 7, 6}};
    for (int mask = 0; mask < 256; mask++) {
      int parent[12];
      std::iota(parent, parent + 12, 0);
      auto find = [&](int x) { while (parent[x] != x) x = parent[x] = parent[parent[x]]; return x; };
      auto join = [&](int x, int y) { parent[find(x)] = find(y); };
      bool crossing[12];
      for (int i = 0; i < 12; i++) crossing[i] = ((mask >> edgeCorners[i][0]) & 1) != ((mask >> edgeCorners[i][1]) & 1);
      for (auto &face : faces) {
        int edges[4];
        for (int i = 0; i < 4; i++) edges[i] = byCorners[{face[i], face[(i + 1) % 4]}];
        int count = 0;
        int list[4];
        for (int i = 0; i < 4; i++) if (crossing[edges[i]]) list[count++] = i;
        if (count == 2) join(edges[list[0]], edges[list[1]]);
        else if (count == 4) {
          if ((mask >> face[0]) & 1) {  // corners 0 and 2 inside: the lines go around corners 1 and 3
            join(edges[0], edges[1]);
            join(edges[2], edges[3]);
          } else {
            join(edges[3], edges[0]);
            join(edges[1], edges[2]);
          }
        }
      }
      int next = 0;
      int number[12];
      std::fill(number, number + 12, -1);
      for (int i = 0; i < 12; i++) {
        edgePatch[mask][i] = -1;
        if (!crossing[i]) continue;
        int root = find(i);
        if (number[root] < 0) number[root] = next++;
        edgePatch[mask][i] = number[root];
      }
      patches[mask] = next;
    }
  }
};
static const Cube cube;

// ---- QEF anchors
struct Anchor { Vec3s position; float feature; Coord cell; };

// One patch's vertex: edge crossings, trilinear normals, the regularized QEF (FaithC's lambda_n 1, lambda_d 0.1), clamped to its voxel.
static Anchor anchorOf(const Coord &ijk, const float d[8], float iso, int mask, int patch) {
  double points[12][3], normals[12][3];
  int count = 0;
  double mean[3] = {0, 0, 0};
  for (int e = 0; e < 12; e++) {
    if (cube.edgePatch[mask][e] != patch) continue;
    int a = cube.edgeCorners[e][0], b = cube.edgeCorners[e][1];
    double t = (iso - d[a]) / (d[b] - d[a]);
    double u[3];
    for (int k = 0; k < 3; k++) {
      double ca = (a >> k) & 1, cb = (b >> k) & 1;
      u[k] = ca + t * (cb - ca);
      points[count][k] = u[k];
      mean[k] += u[k];
    }
    double x = u[0], y = u[1], z = u[2];
    double gx = (1 - y) * (1 - z) * (d[1] - d[0]) + y * (1 - z) * (d[3] - d[2]) + (1 - y) * z * (d[5] - d[4]) + y * z * (d[7] - d[6]);
    double gy = (1 - x) * (1 - z) * (d[2] - d[0]) + x * (1 - z) * (d[3] - d[1]) + (1 - x) * z * (d[6] - d[4]) + x * z * (d[7] - d[5]);
    double gz = (1 - x) * (1 - y) * (d[4] - d[0]) + x * (1 - y) * (d[5] - d[1]) + (1 - x) * y * (d[6] - d[2]) + x * y * (d[7] - d[3]);
    double len = std::sqrt(gx * gx + gy * gy + gz * gz);
    if (len < 1e-12) { gx = 0; gy = 0; gz = 0; len = 1; }
    normals[count][0] = gx / len;
    normals[count][1] = gy / len;
    normals[count][2] = gz / len;
    count++;
  }
  for (double &m : mean) m /= count;
  const double lambdaD = 0.1;
  double A[3][3] = {{lambdaD, 0, 0}, {0, lambdaD, 0}, {0, 0, lambdaD}};
  double rhs[3] = {0, 0, 0};
  double average[3] = {0, 0, 0};
  for (int i = 0; i < count; i++) {
    double *n = normals[i];
    double offset = n[0] * (points[i][0] - mean[0]) + n[1] * (points[i][1] - mean[1]) + n[2] * (points[i][2] - mean[2]);
    for (int r = 0; r < 3; r++) {
      rhs[r] += n[r] * offset;
      average[r] += n[r];
      for (int c = 0; c < 3; c++) A[r][c] += n[r] * n[c];
    }
  }
  // symmetric positive definite: Cholesky
  double L[3][3] = {{0}};
  L[0][0] = std::sqrt(A[0][0]);
  L[1][0] = A[1][0] / L[0][0];
  L[2][0] = A[2][0] / L[0][0];
  L[1][1] = std::sqrt(A[1][1] - L[1][0] * L[1][0]);
  L[2][1] = (A[2][1] - L[2][0] * L[1][0]) / L[1][1];
  L[2][2] = std::sqrt(A[2][2] - L[2][0] * L[2][0] - L[2][1] * L[2][1]);
  double y0 = rhs[0] / L[0][0];
  double y1 = (rhs[1] - L[1][0] * y0) / L[1][1];
  double y2 = (rhs[2] - L[2][0] * y0 - L[2][1] * y1) / L[2][2];
  double x2 = y2 / L[2][2];
  double x1 = (y1 - L[2][1] * x2) / L[1][1];
  double x0 = (y0 - L[1][0] * x1 - L[2][0] * x2) / L[0][0];
  double out[3] = {std::clamp(mean[0] + x0, 0.0, 1.0), std::clamp(mean[1] + x1, 0.0, 1.0), std::clamp(mean[2] + x2, 0.0, 1.0)};
  double len = std::sqrt(average[0] * average[0] + average[1] * average[1] + average[2] * average[2]);
  double feature = 0;
  if (len > 1e-12) {
    double lowest = 1;
    for (int i = 0; i < count; i++) lowest = std::min(lowest, (normals[i][0] * average[0] + normals[i][1] * average[1] + normals[i][2] * average[2]) / len);
    feature = 1 - lowest;
  }
  return {Vec3s(float(ijk.x() + out[0]), float(ijk.y() + out[1]), float(ijk.z() + out[2])), float(feature), ijk};
}

static inline int readCube(const FloatReader &acc, const Coord &ijk, float iso, float d[8]) {
  int mask = 0;
  for (int c = 0; c < 8; c++) {
    d[c] = acc.getValue(ijk.offsetBy(c & 1, (c >> 1) & 1, (c >> 2) & 1));
    if (d[c] < iso) mask |= 1 << c;
  }
  return mask;
}

// Every patch of every cell of the contour, with where each cell's first vertex is when `index` is given.
static std::vector<Anchor> anchors(const FloatTree &tree, float iso, Int32Tree *index) {
  openvdb::tree::LeafManager<const FloatTree> leaves(tree);
  std::vector<std::vector<Anchor>> perLeaf(leaves.leafCount());
  std::vector<int32_t> bases(leaves.leafCount() + 1, 0);
  oneapi::tbb::parallel_for(size_t(0), leaves.leafCount(), [&](size_t l) {
    FloatReader acc(tree);
    auto &out = perLeaf[l];
    float d[8];
    for (auto it = leaves.leaf(l).cbeginValueOn(); it; ++it) {
      Coord ijk = it.getCoord();
      int mask = readCube(acc, ijk, iso, d);
      if (mask == 0 || mask == 255) continue;
      for (int p = 0; p < cube.patches[mask]; p++) out.push_back(anchorOf(ijk, d, iso, mask, p));
    }
  });
  for (size_t l = 0; l < perLeaf.size(); l++) bases[l + 1] = bases[l] + int32_t(perLeaf[l].size());
  std::vector<Anchor> all(bases.back());
  oneapi::tbb::parallel_for(size_t(0), perLeaf.size(), [&](size_t l) {
    std::copy(perLeaf[l].begin(), perLeaf[l].end(), all.begin() + bases[l]);
    std::vector<Anchor>().swap(perLeaf[l]);
  });
  if (index) {
    // leaves are visited in the same order, and a leaf's cells in the same order, so the running count is each cell's first vertex
    oneapi::tbb::parallel_for(size_t(0), leaves.leafCount(), [&](size_t l) {
      FloatReader acc(tree);
      IntWriter out(*index);
      float d[8];
      int32_t next = bases[l];
      for (auto it = leaves.leaf(l).cbeginValueOn(); it; ++it) {
        Coord ijk = it.getCoord();
        int mask = readCube(acc, ijk, iso, d);
        if (mask == 0 || mask == 255) continue;
        out.setValueOnly(ijk, next);
        next += cube.patches[mask];
      }
    });
  }
  return all;
}

// The quads around every crossing grid edge, wound outward.
typedef std::array<int32_t, 4> Quad;
static std::vector<Quad> quadsOf(const FloatTree &tree, float iso, const Int32Tree &index, size_t &missing) {
  openvdb::tree::LeafManager<const FloatTree> leaves(tree);
  std::vector<std::vector<Quad>> perLeaf(leaves.leafCount());
  std::atomic<size_t> holes{0};
  oneapi::tbb::parallel_for(size_t(0), leaves.leafCount(), [&](size_t l) {
    FloatReader acc(tree);
    IntReader ids(index);
    auto &out = perLeaf[l];
    float d[8];
    for (auto it = leaves.leaf(l).cbeginValueOn(); it; ++it) {
      Coord ijk = it.getCoord();
      bool inside = it.getValue() < iso;
      for (int axis = 0; axis < 3; axis++) {
        Coord other = ijk;
        other[axis] += 1;
        if ((acc.getValue(other) < iso) == inside) continue;
        int b = (axis + 1) % 3, c = (axis + 2) % 3;
        const int offsets[4][2] = {{-1, -1}, {0, -1}, {0, 0}, {-1, 0}};
        Quad quad;
        bool whole = true;
        for (int q = 0; q < 4; q++) {
          Coord cell = ijk;
          cell[b] += offsets[q][0];
          cell[c] += offsets[q][1];
          int lb = -offsets[q][0], lc = -offsets[q][1];
          int edge;
          if (axis == 0) edge = lb + 2 * lc;            // y, z
          else if (axis == 1) edge = 4 + lc + 2 * lb;   // x (c), z (b)
          else edge = 8 + lb + 2 * lc;                  // x, y
          int mask = readCube(acc, cell, iso, d);
          int patch = cube.edgePatch[mask][edge];
          int32_t base = ids.getValue(cell);
          if (patch < 0 || base < 0) { whole = false; break; }
          quad[q] = base + patch;
        }
        if (!whole) { holes++; continue; }
        if (!inside) std::swap(quad[1], quad[3]);
        out.push_back(quad);
      }
    }
  });
  missing = holes;
  size_t total = 0;
  for (auto &part : perLeaf) total += part.size();
  std::vector<Quad> all;
  all.reserve(total);
  for (auto &part : perLeaf) { all.insert(all.end(), part.begin(), part.end()); std::vector<Quad>().swap(part); }
  return all;
}

// Each quad split along the diagonal that folds least; then any diagonal lying on an edge that already exists elsewhere is turned. What is left are two cells joined twice through an
// ambiguous face (a tunnel under a voxel wide): their cells are returned, to be filled and contoured again.
static std::vector<uint8_t> splitQuads(const std::vector<Quad> &quads, const std::vector<Anchor> &verts, std::vector<Coord> &tunnels) {
  std::vector<uint8_t> second(quads.size(), 0);
  auto normal = [&](int32_t i, int32_t j, int32_t k) {
    return (verts[j].position - verts[i].position).cross(verts[k].position - verts[i].position).unitSafe();
  };
  oneapi::tbb::parallel_for(size_t(0), quads.size(), [&](size_t i) {
    auto &q = quads[i];
    float one = normal(q[0], q[1], q[2]).dot(normal(q[0], q[2], q[3]));
    float two = normal(q[0], q[1], q[3]).dot(normal(q[1], q[2], q[3]));
    second[i] = two > one;
  });
  struct Record { uint64_t key; uint32_t quad; uint32_t diagonal; };
  auto keyOf = [](int32_t a, int32_t b) { return (uint64_t(uint32_t(std::min(a, b))) << 32) | uint32_t(std::max(a, b)); };
  std::vector<Record> records(quads.size() * 5);
  for (int pass = 0; pass < 12; pass++) {
    oneapi::tbb::parallel_for(size_t(0), quads.size(), [&](size_t i) {
      auto &q = quads[i];
      for (int k = 0; k < 4; k++) records[5 * i + k] = {keyOf(q[k], q[(k + 1) & 3]), uint32_t(i), 0};
      records[5 * i + 4] = second[i] ? Record{keyOf(q[1], q[3]), uint32_t(i), 1} : Record{keyOf(q[0], q[2]), uint32_t(i), 1};
    });
    oneapi::tbb::parallel_sort(records.begin(), records.end(), [](const Record &a, const Record &b) { return a.key < b.key; });
    size_t flips = 0;
    tunnels.clear();
    for (size_t i = 0; i < records.size();) {
      size_t j = i;
      int faces = 0;
      while (j < records.size() && records[j].key == records[i].key) { faces += records[j].diagonal ? 2 : 1; j++; }
      if (faces > 2) {
        bool turned = false;
        for (size_t k = i; k < j; k++) if (records[k].diagonal) { second[records[k].quad] ^= 1; flips++; turned = true; break; }
        if (!turned) {
          int32_t a = int32_t(records[i].key >> 32);
          tunnels.push_back(verts[a].cell);
        }
      }
      i = j;
    }
    printf("[thin] pass %d: %zu diagonals turned, %zu tunnels\n", pass, flips, tunnels.size());
    fflush(stdout);
    if (!flips) break;
  }
  return second;
}

static inline uint64_t mix(uint64_t x) {
  x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
  return x;
}

static double facetArea(const K::Point_3 &a, const K::Point_3 &b, const K::Point_3 &c) {
  double ux = b.x() - a.x(), uy = b.y() - a.y(), uz = b.z() - a.z();
  double vx = c.x() - a.x(), vy = c.y() - a.y(), vz = c.z() - a.z();
  double x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
  return 0.5 * std::sqrt(x * x + y * y + z * z);
}

static int decimate(int argc, char **argv) {
  namespace SMS = CGAL::Surface_mesh_simplification;
  typedef CGAL::Surface_mesh<K::Point_3> Mesh;
  typedef SMS::GarlandHeckbert_plane_policies<Mesh, K> GH;
  typedef SMS::Bounded_normal_change_placement<GH::Get_placement> Placement;
  auto vin = readAll<float>(argv[2]);
  auto fin = readAll<int32_t>(argv[3]);
  size_t target = std::stoull(argv[6]);
  Mesh mesh;
  mesh.reserve(vin.size() / 3, fin.size() / 2, fin.size() / 3);
  std::vector<Mesh::Vertex_index> ids(vin.size() / 3);
  for (size_t i = 0; i < ids.size(); i++) ids[i] = mesh.add_vertex(K::Point_3(vin[3 * i], vin[3 * i + 1], vin[3 * i + 2]));
  size_t refused = 0;
  for (size_t i = 0; i < fin.size() / 3; i++) {
    if (mesh.add_face(ids[fin[3 * i]], ids[fin[3 * i + 1]], ids[fin[3 * i + 2]]) == Mesh::null_face()) refused++;
  }
  printf("[decimate] %zu faces in, %zu refused, target %zu\n", size_t(mesh.number_of_faces()), refused, target);
  fflush(stdout);
  GH gh(mesh);
  Placement placement(gh.get_placement());
  SMS::Edge_count_stop_predicate<Mesh> stop(target * 3 / 2);
  int removed = SMS::edge_collapse(mesh, stop, CGAL::parameters::get_cost(gh.get_cost()).get_placement(placement));
  mesh.collect_garbage();
  printf("[decimate] removed %d edges, %zu faces left in %.1fs\n", removed, size_t(mesh.number_of_faces()), seconds());
  std::vector<float> vout;
  vout.reserve(mesh.number_of_vertices() * 3);
  for (auto v : mesh.vertices()) { auto &p = mesh.point(v); vout.push_back(float(p.x())); vout.push_back(float(p.y())); vout.push_back(float(p.z())); }
  std::vector<int32_t> fout;
  fout.reserve(mesh.number_of_faces() * 3);
  for (auto f : mesh.faces()) for (auto v : CGAL::vertices_around_face(mesh.halfedge(f), mesh)) fout.push_back(int32_t(uint32_t(v)));
  writeAll(argv[4], vout.data(), vout.size());
  writeAll(argv[5], fout.data(), fout.size());
  return 0;
}

// wtivo <in.v float64> <in.f int32> <out.v float32> <out.f int32> <stats.json> <res> <final res> <proxy points> <lambda fill> <threads> [thin iso in voxels] [point feature weight]
int main(int argc, char **argv) {
  if (argc > 1 && !strcmp(argv[1], "decimate")) {
    oneapi::tbb::global_control threads(oneapi::tbb::global_control::max_allowed_parallelism, 8);
    return decimate(argc, argv);
  }
  if (argc < 11) { fprintf(stderr, "usage\n"); return 2; }
  openvdb::initialize();
  const std::string inV = argv[1], inF = argv[2], outV = argv[3], outF = argv[4], statsPath = argv[5];
  const int R = std::stoi(argv[6]), finalR = std::stoi(argv[7]);
  const size_t budget = std::stoull(argv[8]);
  const double lambdaFill = std::stod(argv[9]);
  const int threadCount = std::stoi(argv[10]);
  const float thinIso = argc > 11 ? std::stof(argv[11]) : 0.0f;
  const float featureWeight = argc > 12 ? std::stof(argv[12]) : 1.5f;
  oneapi::tbb::global_control threads(oneapi::tbb::global_control::max_allowed_parallelism, threadCount);
  const int total = 7;

  auto vertices = readAll<double>(inV);
  auto faces = readAll<int32_t>(inF);
  double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
  for (size_t i = 0; i < vertices.size(); i += 3) for (int k = 0; k < 3; k++) { lo[k] = std::min(lo[k], vertices[i + k]); hi[k] = std::max(hi[k], vertices[i + k]); }
  double span = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]});
  const double eps = 1.0;                                    // the shell: one voxel (WTiVo's proxy_eps_scale 1, in voxel units)
  const double labelThreshold = eps - 1e-4 * double(R - 1);  // WTiVo's EPS - 1e-4 in a unit box
  const double toVoxel = double(R - 1) / span * (1.0 - 2.0 / R);
  std::vector<Vec3s> points(vertices.size() / 3);
  for (size_t i = 0; i < points.size(); i++)
    points[i] = Vec3s(float((vertices[3 * i] - lo[0]) * toVoxel + 2.0), float((vertices[3 * i + 1] - lo[1]) * toVoxel + 2.0), float((vertices[3 * i + 2] - lo[2]) * toVoxel + 2.0));
  std::vector<Vec3I> tris(faces.size() / 3);
  for (size_t i = 0; i < tris.size(); i++) tris[i] = Vec3I(faces[3 * i], faces[3 * i + 1], faces[3 * i + 2]);
  std::vector<double>().swap(vertices);
  std::vector<int32_t>().swap(faces);
  printf("[input] %zu vertices, %zu triangles, span %.5f, R %d, final %d, budget %zu, lambda %.1f, threads %d\n", points.size(), tris.size(), span, R, finalR, budget, lambdaFill, threadCount);

  // 1. thick field
  stage("Thick distance field", 0, total);
  auto xform = openvdb::math::Transform::createLinearTransform(1.0);
  std::vector<Vec4I> noQuads;
  FloatGrid::Ptr udf = openvdb::tools::meshToUnsignedDistanceField<FloatGrid>(*xform, points, tris, noQuads, 3.0f);
  std::vector<Vec3s>().swap(points);
  std::vector<Vec3I>().swap(tris);
  printf("[thick] %.1fs, %llu active voxels, %.2f GB\n", seconds(), (unsigned long long)udf->activeVoxelCount(), udf->memUsage() / 1e9);

  // 2. proxy points
  stage("Proxy points", 1, total);
  auto candidates = anchors(udf->tree(), float(eps), nullptr);
  size_t strong = 0;
  for (auto &a : candidates) if (a.feature > 0.5f) strong++;
  std::vector<uint32_t> chosen(candidates.size());
  std::iota(chosen.begin(), chosen.end(), 0);
  if (candidates.size() > budget) {
    // weighted sampling without replacement: the largest key = weight / -log(u) wins, so features survive first
    std::vector<float> keys(candidates.size());
    oneapi::tbb::parallel_for(size_t(0), candidates.size(), [&](size_t i) {
      double u = (mix(i + 1) >> 11) * (1.0 / 9007199254740992.0);
      keys[i] = float((1.0 + featureWeight * candidates[i].feature) / -std::log(std::max(u, 1e-12)));
    });
    std::nth_element(chosen.begin(), chosen.begin() + budget, chosen.end(), [&](uint32_t a, uint32_t b) { return keys[a] > keys[b]; });
    chosen.resize(budget);
  }
  printf("[proxy] %.1fs, %zu candidates, %zu kept, %zu strong features\n", seconds(), candidates.size(), chosen.size(), strong);
  std::vector<K::Point_3> proxy;
  proxy.reserve(chosen.size());
  for (uint32_t i : chosen) {
    // a thousandth of a voxel of noise keeps clamped anchors off exact grid planes, where CGAL would fall back to exact arithmetic
    uint64_t h = mix(i + 12345);
    auto wiggle = [](uint64_t bits) { return (double(bits & 0xfffff) / 1048575.0 - 0.5) * 0.002; };
    auto &p = candidates[i].position;
    proxy.emplace_back(p.x() + wiggle(h), p.y() + wiggle(h >> 20), p.z() + wiggle(h >> 40));
  }
  std::vector<Anchor>().swap(candidates);
  std::vector<uint32_t>().swap(chosen);

  // 3. Delaunay
  stage("Delaunay tetrahedra", 2, total);
  Delaunay::Lock_data_structure locks(CGAL::Bbox_3(-4, -4, -4, R + 4, R + 4, R + 4), 128);
  Delaunay dt(proxy.begin(), proxy.end(), &locks);
  dt.set_lock_data_structure(nullptr);
  size_t pointCount = proxy.size();
  std::vector<K::Point_3>().swap(proxy);
  std::vector<Delaunay::Cell_handle> cells;
  cells.reserve(dt.number_of_cells());
  for (auto c = dt.all_cells_begin(); c != dt.all_cells_end(); ++c) { c->info() = uint32_t(cells.size()); cells.push_back(c); }
  {
    int32_t next = 0;
    for (auto v = dt.finite_vertices_begin(); v != dt.finite_vertices_end(); ++v) v->info() = next++;
  }
  const size_t cellCount = cells.size();
  printf("[delaunay] %.1fs, %zu points, %zu cells\n", seconds(), pointCount, cellCount);

  // 4. labels: 0 solid (in the shell), 1 free, 2 free on the hull (the sink), 3 the infinite cells
  stage("Labelling cells", 3, total);
  std::vector<uint8_t> labels(cellCount);
  {
    const FloatTree &tree = udf->tree();
    oneapi::tbb::parallel_for(size_t(0), cellCount, [&](size_t i) {
      auto c = cells[i];
      if (dt.is_infinite(c)) { labels[i] = 3; return; }
      FloatReader acc(tree);
      double x = 0, y = 0, z = 0;
      for (int k = 0; k < 4; k++) { auto &p = c->vertex(k)->point(); x += p.x(); y += p.y(); z += p.z(); }
      float value = openvdb::tools::BoxSampler::sample(acc, openvdb::Vec3d(x / 4, y / 4, z / 4));
      labels[i] = value <= float(labelThreshold) ? 0 : 1;
    });
    oneapi::tbb::parallel_for(size_t(0), cellCount, [&](size_t i) {
      if (labels[i] != 1) return;
      for (int k = 0; k < 4; k++) if (dt.is_infinite(cells[i]->neighbor(k))) { labels[i] = 2; return; }
    });
  }
  udf.reset();
  size_t solid = 0, sinkCells = 0;
  for (auto l : labels) { solid += l == 0; sinkCells += l == 2; }
  printf("[labels] %.1fs, %zu solid, %zu on the hull\n", seconds(), solid, sinkCells);

  // 5. the cut, on free cells only. A component of free cells that never reaches the hull is inside; one that never touches the shell is outside; only the rest needs the flow.
  stage("Cutting cells", 4, total);
  std::vector<int32_t> node(cellCount, -1);
  int32_t freeCount = 0;
  for (size_t i = 0; i < cellCount; i++) if (labels[i] == 1) node[i] = freeCount++;
  std::vector<int32_t> parent(freeCount);
  std::iota(parent.begin(), parent.end(), 0);
  auto find = [&](int32_t x) { while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; };
  for (size_t i = 0; i < cellCount; i++) {
    if (node[i] < 0) continue;
    for (int k = 0; k < 4; k++) {
      int32_t other = node[cells[i]->neighbor(k)->info()];
      if (other >= 0) { int32_t a = find(node[i]), b = find(other); if (a != b) parent[a] = b; }
    }
  }
  std::vector<uint8_t> touches(freeCount, 0);  // bit 0 the shell, bit 1 the hull
  for (size_t i = 0; i < cellCount; i++) {
    if (node[i] < 0) continue;
    uint8_t bits = 0;
    for (int k = 0; k < 4; k++) {
      uint8_t l = labels[cells[i]->neighbor(k)->info()];
      if (l == 0) bits |= 1;
      else if (l == 2) bits |= 2;
    }
    touches[find(node[i])] |= bits;
  }
  std::vector<int32_t> flowNode(freeCount, -1);
  int32_t flowCount = 0;
  std::vector<uint8_t> inside(cellCount, 0);
  for (size_t i = 0; i < cellCount; i++) {
    if (labels[i] == 0) { inside[i] = 1; continue; }
    if (node[i] < 0) continue;
    uint8_t bits = touches[find(node[i])];
    if (bits == 3) flowNode[node[i]] = flowCount++;
    else if (!(bits & 2)) inside[i] = 1;  // shut in by the shell
  }
  std::vector<int32_t>().swap(parent);
  std::vector<uint8_t>().swap(touches);
  const double areaScale = 256.0;
  size_t edgeCount = 0;
  for (size_t i = 0; i < cellCount; i++) {
    if (node[i] < 0 || flowNode[node[i]] < 0) continue;
    for (int k = 0; k < 4; k++) {
      auto n = cells[i]->neighbor(k);
      if (n->info() > i && node[n->info()] >= 0 && flowNode[node[n->info()]] >= 0) edgeCount++;
    }
  }
  printf("[cut] %.1fs, %d free cells, %d in the flow, %zu edges\n", seconds(), freeCount, flowCount, edgeCount);
  fflush(stdout);
  long long flow = 0;
  if (flowCount > 0) {
    FlowGraph graph(flowCount, int(edgeCount));
    graph.add_node(flowCount);
    for (size_t i = 0; i < cellCount; i++) {
      if (node[i] < 0) continue;
      int32_t u = flowNode[node[i]];
      if (u < 0) continue;
      auto c = cells[i];
      int64_t toSource = 0, toSink = 0;
      for (int k = 0; k < 4; k++) {
        auto n = c->neighbor(k);
        size_t j = n->info();
        uint8_t l = labels[j];
        bool shell = l == 0;
        bool sink = l == 2;
        bool freeOther = node[j] >= 0 && flowNode[node[j]] >= 0;
        if (!shell && !sink && !(freeOther && j > i)) continue;
        double area = facetArea(c->vertex((k + 1) & 3)->point(), c->vertex((k + 2) & 3)->point(), c->vertex((k + 3) & 3)->point());
        int64_t cheap = std::max<int64_t>(1, int64_t(area * areaScale));
        int64_t dear = std::max<int64_t>(1, int64_t(area * areaScale * (1.0 + lambdaFill)));
        if (shell) toSource += cheap;
        else if (sink) toSink += dear;
        else graph.add_edge(u, flowNode[node[j]], dear, dear);
      }
      if (toSource || toSink) graph.add_tweights(u, toSource, toSink);
    }
    printf("[cut] graph built %.1fs\n", seconds());
    fflush(stdout);
    flow = graph.maxflow();
    printf("[cut] flow %lld in %.1fs\n", flow, seconds());
    for (size_t i = 0; i < cellCount; i++) {
      if (node[i] < 0) continue;
      int32_t u = flowNode[node[i]];
      if (u >= 0 && graph.what_segment(u) == FlowGraph::SOURCE) inside[i] = 1;
    }
  }
  std::vector<int32_t>().swap(flowNode);
  std::vector<int32_t>().swap(node);
  std::vector<uint8_t>().swap(labels);

  // the surface between inside and everything else, wound outward
  stage("Cut surface", 5, total);
  std::vector<int32_t> vertexMap(dt.number_of_vertices(), -1);
  std::vector<Vec3s> cutPoints;
  std::vector<Vec3I> cutTris;
  for (size_t i = 0; i < cellCount; i++) {
    if (!inside[i]) continue;
    auto c = cells[i];
    for (int k = 0; k < 4; k++) {
      auto n = c->neighbor(k);
      if (inside[n->info()]) continue;
      int ids[3] = {(k + 1) & 3, (k + 2) & 3, (k + 3) & 3};
      const K::Point_3 &a = c->vertex(ids[0])->point(), &b = c->vertex(ids[1])->point(), &d = c->vertex(ids[2])->point(), &p = c->vertex(k)->point();
      double ux = b.x() - a.x(), uy = b.y() - a.y(), uz = b.z() - a.z(), vx = d.x() - a.x(), vy = d.y() - a.y(), vz = d.z() - a.z();
      double nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
      if (nx * (p.x() - a.x()) + ny * (p.y() - a.y()) + nz * (p.z() - a.z()) > 0) std::swap(ids[1], ids[2]);
      Vec3I tri;
      for (int t = 0; t < 3; t++) {
        auto v = c->vertex(ids[t]);
        int32_t &slot = vertexMap[v->info()];
        if (slot < 0) {
          slot = int32_t(cutPoints.size());
          auto &q = v->point();
          cutPoints.emplace_back(float(q.x()), float(q.y()), float(q.z()));
        }
        tri[t] = slot;
      }
      cutTris.push_back(tri);
    }
  }
  std::vector<int32_t>().swap(vertexMap);
  std::vector<uint8_t>().swap(inside);
  std::vector<Delaunay::Cell_handle>().swap(cells);
  dt.clear();
  printf("[surface] %.1fs, %zu vertices, %zu triangles\n", seconds(), cutPoints.size(), cutTris.size());
  if (cutTris.empty()) { fprintf(stderr, "The cut produced no surface.\n"); return 1; }
  double cutLo[3] = {1e300, 1e300, 1e300}, cutHi[3] = {-1e300, -1e300, -1e300};
  for (auto &p : cutPoints) for (int k = 0; k < 3; k++) { cutLo[k] = std::min(cutLo[k], double(p[k])); cutHi[k] = std::max(cutHi[k], double(p[k])); }

  // 6. thin: signed level set of the cut surface, contoured with one vertex per patch
  stage("Final surface", 6, total);
  const float toFinal = float(finalR - 1) / float(R - 1);
  if (finalR != R) for (auto &p : cutPoints) p *= toFinal;
  FloatGrid::Ptr sdf = openvdb::tools::meshToLevelSet<FloatGrid>(*xform, cutPoints, cutTris, 3.0f);
  std::vector<Vec3s>().swap(cutPoints);
  std::vector<Vec3I>().swap(cutTris);
  printf("[thin] level set %.1fs, %llu active voxels\n", seconds(), (unsigned long long)sdf->activeVoxelCount());
  std::vector<Anchor> finalVerts;
  std::vector<std::array<int32_t, 3>> finalTris;
  for (int attempt = 0;; attempt++) {
    Int32Tree index(sdf->tree(), -1, -1, openvdb::TopologyCopy());
    finalVerts = anchors(sdf->tree(), thinIso, &index);
    size_t missing = 0;
    auto quads = quadsOf(sdf->tree(), thinIso, index, missing);
    if (missing) { fprintf(stderr, "%zu contour edges had a cell outside the band.\n", missing); return 1; }
    std::vector<Coord> tunnels;
    auto second = splitQuads(quads, finalVerts, tunnels);
    printf("[thin] %.1fs, %zu vertices, %zu quads, %zu tunnels\n", seconds(), finalVerts.size(), quads.size(), tunnels.size());
    fflush(stdout);
    if (!tunnels.empty() && attempt < 8) {
      auto write = sdf->getAccessor();
      for (auto &cell : tunnels) for (int c = 0; c < 8; c++) {
        Coord corner = cell.offsetBy(c & 1, (c >> 1) & 1, (c >> 2) & 1);
        if (write.getValue(corner) >= thinIso) write.setValue(corner, thinIso - 0.25f);
      }
      continue;
    }
    if (!tunnels.empty()) { fprintf(stderr, "%zu tunnels would not fill.\n", tunnels.size()); return 1; }
    finalTris.resize(quads.size() * 2);
    oneapi::tbb::parallel_for(size_t(0), quads.size(), [&](size_t i) {
      auto &q = quads[i];
      if (second[i]) {
        finalTris[2 * i] = {q[0], q[1], q[3]};
        finalTris[2 * i + 1] = {q[1], q[2], q[3]};
      } else {
        finalTris[2 * i] = {q[0], q[1], q[2]};
        finalTris[2 * i + 1] = {q[0], q[2], q[3]};
      }
    });
    break;
  }

  // back where the mesh was: WTiVo's bounding-box restore, which also takes back the shell's voxel of growth at the extremes
  double outLo[3] = {1e300, 1e300, 1e300}, outHi[3] = {-1e300, -1e300, -1e300};
  for (auto &v : finalVerts) for (int k = 0; k < 3; k++) { outLo[k] = std::min(outLo[k], double(v.position[k])); outHi[k] = std::max(outHi[k], double(v.position[k])); }
  std::vector<float> out(finalVerts.size() * 3);
  oneapi::tbb::parallel_for(size_t(0), finalVerts.size(), [&](size_t i) {
    for (int k = 0; k < 3; k++) out[3 * i + k] = float(lo[k] + (finalVerts[i].position[k] - outLo[k]) / (outHi[k] - outLo[k]) * (hi[k] - lo[k]));
  });
  writeAll(outV, out.data(), out.size());
  writeAll(outF, reinterpret_cast<const int32_t *>(finalTris.data()), finalTris.size() * 3);
  FILE *s = fopen(statsPath.c_str(), "w");
  fprintf(s, "{\"proxyPoints\": %zu, \"cells\": %zu, \"freeCells\": %d, \"flowCells\": %d, \"flow\": %lld, \"contourFaces\": %zu, \"seconds\": %.1f}\n", pointCount, cellCount, freeCount, flowCount, flow, finalTris.size(), seconds());
  fclose(s);
  printf("[done] %.1fs\n", seconds());
  return 0;
}
