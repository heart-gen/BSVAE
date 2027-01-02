"""bsvae-train and bsvae-sweep-k must build identical models and losses."""

from bsvae.cli import train as train_cli
from bsvae.cli import sweep_k as sweep_cli
from bsvae.cli._common import gmm_loss_kwargs, model_kwargs


def test_train_and_sweep_share_loss_and_model_config(tmp_path):
    common = [
        "--dataset", "x.csv", "--outdir", str(tmp_path), "--no-cuda",
        "--normalize-input", "--bal-type", "uniform", "--latent-corr-strength", "0.5",
        "--masked-recon", "--hier-strength", "0.2", "--tx2gene", "t.tsv",
        "--isoform-stratified", "--free-bits", "0.0",
    ]
    a = train_cli.parse_args(["run"] + common)
    b = sweep_cli.parse_args(["sweep"] + common)
    assert gmm_loss_kwargs(a) == gmm_loss_kwargs(b)
    assert model_kwargs(a, 50) == model_kwargs(b, 50)


def test_defaults_agree_between_cli_entry_points(tmp_path):
    a = train_cli.parse_args(["run", "--dataset", "x.csv"])
    b = sweep_cli.parse_args(["sweep", "--dataset", "x.csv"])
    assert gmm_loss_kwargs(a) == gmm_loss_kwargs(b)
    assert a.free_bits == 0.0 and b.free_bits == 0.0
    assert a.bal_type == "entropy" and a.kl_per_element is True


def test_normalize_input_on_by_default(tmp_path):
    for cli, name in ((train_cli, "run"), (sweep_cli, "sweep")):
        assert cli.parse_args([name, "--dataset", "x.csv"]).normalize_input is True
        assert cli.parse_args([name, "--dataset", "x.csv", "--normalize-input"]).normalize_input is True
        off = cli.parse_args([name, "--dataset", "x.csv", "--no-normalize-input"])
        assert off.normalize_input is False
        assert model_kwargs(off, 50)["normalize_input"] is False
        assert gmm_loss_kwargs(off)["normalize_input"] is False


def test_default_components_by_feature_level():
    from bsvae.cli._common import DEFAULT_N_COMPONENTS, resolve_n_modules
    assert DEFAULT_N_COMPONENTS == {"gene": 32, "transcript": 24}
    def parsed(*extra):
        return train_cli.parse_args(["run", "--dataset", "x.csv", *extra])
    assert model_kwargs(parsed(), 50)["n_modules"] == 32
    assert model_kwargs(parsed("--tx2gene", "t.tsv"), 50)["n_modules"] == 24
    assert model_kwargs(parsed("--feature-level", "transcript"), 50)["n_modules"] == 24
    assert model_kwargs(parsed("--tx2gene", "t.tsv", "--feature-level", "gene"), 50)["n_modules"] == 32
    assert model_kwargs(parsed("--tx2gene", "t.tsv", "-K", "40"), 50)["n_modules"] == 40
    a = parsed("--tx2gene", "t.tsv")
    assert resolve_n_modules(a) == 24 and (a.n_modules, a.feature_level) == (24, "transcript")
    b = parsed("-K", "40")
    assert resolve_n_modules(b) == 40 and (b.n_modules, b.feature_level) == (40, "gene")
    # the gene-level default grows with the number of genes; the transcript level and an explicit count do not
    g = parsed()
    assert resolve_n_modules(g, n_rows=20000) == 96 and g.n_modules == 96
    t = parsed("--tx2gene", "t.tsv")
    assert resolve_n_modules(t, n_rows=133000) == 24
    e = parsed("-K", "40")
    assert resolve_n_modules(e, n_rows=20000) == 40
    # bsvae-sweep-k sets the count per K itself; the flags parse the same way
    s = sweep_cli.parse_args(["sweep", "--dataset", "x.csv", "--feature-level", "transcript"])
    assert s.n_modules is None and s.feature_level == "transcript"


def test_gene_default_grows_with_the_number_of_genes():
    """32 x (genes / 3,000) ^ 0.5 on the log grid 16-256, never below 32; 24 at transcript level at any size."""
    from bsvae.cli._common import COMPONENT_GRID, default_components
    gene = {None: 32, 0: 32, 500: 32, 3000: 32, 4000: 32, 5000: 48, 8000: 48, 10000: 64, 15000: 64,
            20000: 96, 30000: 96, 40000: 128, 60000: 128, 100000: 192, 200000: 256, 10**7: 256}
    for n, k in gene.items():
        assert default_components("gene", n) == k, n
    for n in (None, 2557, 40000, 133000, 10**7):
        assert default_components("transcript", n) == 24
    counts = [default_components("gene", n) for n in range(1000, 300000, 997)]
    assert counts == sorted(counts) and set(counts) <= set(COMPONENT_GRID)
