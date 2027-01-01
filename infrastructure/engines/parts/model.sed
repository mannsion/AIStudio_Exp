s|^from models import sonata|from partgen.models import sonata|
s|^from utils.misc import smart_load_model|from partgen.utils.misc import smart_load_model|
s|sonata\.load("sonata", repo_id="facebook/sonata", download_root='/root/sonata')|sonata.load(os.environ['SONATA_CKPT'])|
