"""The training scripts: the in-domain rule and the ONNX export of a linear model."""
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("onnxruntime")
from sklearn.linear_model import SGDClassifier  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402

from benchmarks.datasets import DATASETS, Dataset, Sentence  # noqa: E402
from train import data as train_data  # noqa: E402
from train.data import guard, in_domain, parts, sentence_hash, sentence_key, weights  # noqa: E402
from train.common import export_linear, featurize, one_hot  # noqa: E402
from train.sklearn_mlp import export as export_mlp  # noqa: E402
from tugatagger.onnx_engine import OnnxTagger  # noqa: E402

DIM = 4096
EXAMPLES = [
    (["O", "gato", "come", "."], ["DET", "NOUN", "VERB", "PUNCT"]),
    (["A", "casa", "é", "bonita", "."], ["DET", "NOUN", "AUX", "ADJ", "PUNCT"]),
    (["Ela", "corre", "muito", "."], ["PRON", "VERB", "ADV", "PUNCT"]),
]


def test_in_domain():
    assert in_domain("bosque", ["bosque"])
    assert in_domain("floresta-bosque", ["bosque"])
    assert not in_domain("floresta-bosque", ["gsd"])
    assert not in_domain("pud", ["bosque", "gsd"])


# Bosque train and Mac-Morpho test write these sentences with other token boundaries.
LEAKS = [
    ("O governo teve que elevar de 15 % para 20 % o percentual de os recursos de os tributos que vão fazer parte "
     "de o FSE para compensar a perda de recursos de o Fundo de Participação de os Estados e municípios .",
     "O governo teve que elevar de 15 % para 20 % o percentual de os recursos de os tributos que vão fazer parte "
     "de o FSE para compensar a perda de recursos de o Fundo de Participação dos Estados e municípios ."),
    ("Para contatos telefônicos , ligue ( 011 ) 224-3896 entre 14h e 18h , de segunda a sexta-feira .",
     "Para contatos telefônicos , ligue ( 011 224-3896 ) entre 14h e 18h , de segunda a sexta-feira ."),
]


@pytest.mark.parametrize("train, test", LEAKS)
def test_sentence_hash_ignores_tokenization(train, test):
    assert sentence_hash(train.split()) == sentence_hash(test.split())


def test_sentence_hash_joins_contractions_and_cintil_underscores():
    assert sentence_hash(["Vem", "de_", "o", "Porto"]) == sentence_hash(["vem", "do", "porto"])
    assert sentence_hash(["vou", "a", "a", "praia"]) == sentence_hash(["vou", "à", "praia"])


def test_por_article_contracts_to_pel_plus_article():
    assert sentence_key(["por", "o", "rio"]) == sentence_key(["pelo", "rio"])
    assert sentence_key(["por", "as", "ruas"]) == sentence_key(["pelas", "ruas"])


def test_sentence_hash_ignores_case():
    assert sentence_hash(["O", "Gato"]) == sentence_hash(["o", "gato"])
    assert sentence_hash(["o", "gato"]) != sentence_hash(["o", "gatos"])


def test_one_hot_counts_repeated_ids():
    m = one_hot(np.array([[3, 3, 5]]), 8).toarray()
    assert m[0].tolist() == [0, 0, 0, 2, 0, 1, 0, 0]


def round_trip(model, export, tmp_path):
    """Fit on EXAMPLES, export, and tag the same sentences with the ONNX model."""
    ids, tags = featurize(EXAMPLES, DIM)
    x = one_hot(ids, DIM)
    model.fit(x, tags)
    export(model, DIM, tmp_path)
    labels = [str(c) for c in model.classes_]
    (tmp_path / "tagger.json").write_text(
        '{"labels": %s, "features": {"name": "window-v1", "params": {"dim": %d}}}' % (str(labels).replace("'", '"'), DIM))
    tagger = OnnxTagger.load(str(tmp_path))
    onnx_tags = [t for words, _ in EXAMPLES for _, t in tagger.tag(" ".join(words))]
    assert onnx_tags == list(model.predict(x))
    assert onnx_tags == [t for _, tags in EXAMPLES for t in tags]


def test_logreg_export_matches_sklearn(tmp_path):
    round_trip(SGDClassifier(loss="log_loss", max_iter=20, tol=None, random_state=0), export_linear, tmp_path)


def test_linearsvc_export_matches_sklearn(tmp_path):
    round_trip(LinearSVC(C=1.0, random_state=0), export_linear, tmp_path)


def test_mlp_export_matches_sklearn(tmp_path):
    round_trip(MLPClassifier(hidden_layer_sizes=(16,), max_iter=300, random_state=0), export_mlp, tmp_path)


def test_mlp_script_writes_a_loadable_model(tmp_path, monkeypatch):
    """The script's own tagger.json must load: the features spec takes only the params it lists."""
    from train import common, sklearn_mlp
    pooled = {"bosque": {"train": EXAMPLES, "dev": [(["A", "gata", "come", "."], ["DET", "NOUN", "VERB", "PUNCT"])], "test": []}, "gsd": {"train": [], "dev": [], "test": [ex("O gato corre .")]}}
    monkeypatch.setattr(common, "build", lambda sources, seed, cap: guard(pooled, ["bosque"]))
    monkeypatch.setattr("sys.argv", ["mlp", "--out", str(tmp_path), "--dim", str(DIM), "--hidden", "8"])
    common.run("", "unused", DIM, sklearn_mlp.candidates, sklearn_mlp.export, sklearn_mlp.fit, sklearn_mlp.add_args)
    assert OnnxTagger.load(str(tmp_path)).tag("O gato come .")[0][0] == "O"
    config = json.loads((tmp_path / "tagger.json").read_text())
    assert config["trained_on"]["treebanks"] == ["bosque"]
    assert config["metrics"]["upos_test"]["gsd"]["in_domain"] is False


def ex(text):
    words = text.split()
    return words, ["X"] * len(words)


def test_leak_guard_drops_a_test_sentence_copied_into_another_corpus():
    """A gsd test sentence in the bosque train and dev parts, with other token boundaries, is dropped from both."""
    pooled = {
        "bosque": {"train": [ex("vem de o Porto ."), ex("o gato come .")], "dev": [ex("Vem do Porto"), ex("a casa .")],
                   "test": [ex("ela corre .")]},
        "gsd": {"train": [ex("o gato come .")], "dev": [], "test": [ex("vem do porto .")]},
    }
    out = guard(pooled, ["bosque", "gsd"])
    assert out.train == {"bosque": [ex("o gato come .")], "gsd": []}
    assert out.dev["bosque"] == [ex("a casa .")]
    assert out.rows["bosque"]["dropped_leak"] == 1 and out.rows["bosque"]["dev_dropped_leak"] == 1
    assert out.rows["gsd"]["dropped_dup"] == 1


def test_empty_key_is_no_leak_but_still_dedups():
    pooled = {"bosque": {"train": [ex("- ."), ex("o gato .")], "dev": [], "test": []},
              "gsd": {"train": [ex("« ; »")], "dev": [], "test": [ex("( . )")]}}
    out = guard(pooled, ["bosque", "gsd"])
    assert sorted(out.train["bosque"]) == sorted([ex("- ."), ex("o gato .")])
    assert out.rows["bosque"]["dropped_leak"] == 0
    assert out.train["gsd"] == [] and out.rows["gsd"]["dropped_dup"] == 1


def test_same_corpus_test_bans_only_while_its_treebank_is_out():
    pooled = {"bosque": {"train": [ex("o gato come .")], "dev": [], "test": []},
              "floresta-bosque": {"train": [], "dev": [], "test": [ex("o gato come .")]}}
    assert guard(pooled, ["bosque"]).train["bosque"] == [ex("o gato come .")]
    assert guard(pooled, ["gsd"]).rows["bosque"]["train_sentences"] == 0


@pytest.mark.parametrize("name", [n for n, d in DATASETS.items() if d.reader and d.every > 1 and not d.access])
def test_test_part_is_the_benchmark_test_rule(name, monkeypatch):
    """parts() test equals what benchmarks.datasets.load scores, and the three parts cover the corpus once."""
    sentences = [Sentence(str(i), [(f"w{i}", "NOUN", {})]) for i in range(95)]
    ds = Dataset(**{**DATASETS[name].__dict__, "reader": lambda _: sentences})
    from benchmarks.datasets import load
    got = parts(ds)
    assert [w for w, _ in got["test"]] == [[t[0] for t in s.tokens] for s in load(ds)]
    assert sorted(w[0] for p in got.values() for w, _ in p) == sorted(f"w{i}" for i in range(95))
    assert len(got["dev"]) == len(range(ds.every // 2, 95, ds.every))


def test_a_gated_corpus_is_test_only(monkeypatch, tmp_path):
    """The CINTIL corpora behind a click-through licence give no training data, and the test part is the scored sample."""
    gated = [n for n, d in DATASETS.items() if d.access]
    assert {"cintil-definitions", "cintil-upos", "cintil-corpus"} <= set(gated)
    assert not set(gated) & set(train_data.trainable())
    sentences = [Sentence(str(i), [(f"w{i}", "NOUN", {})]) for i in range(95)]
    ds = Dataset(**{**DATASETS["cintil-upos"].__dict__, "reader": lambda _: sentences})
    monkeypatch.setenv(ds.env_var, str(tmp_path))
    got = parts(ds)
    assert got["train"] == got["dev"] == []
    assert [w for w, _ in got["test"]] == [[f"w{i}"] for i in range(0, 95, 10)]


def test_ud_treebank_with_no_dev_carves_dev_from_train(monkeypatch):
    monkeypatch.setattr(train_data, "split", lambda name, part: [ex(f"{part} {i}") for i in range(30)])
    got = parts(DATASETS["alienista"])
    assert [w[1] for w, _ in got["dev"]] == ["5", "15", "25"]
    assert len(got["train"]) == 27 and len(got["test"]) == 30
    assert parts(DATASETS["pud"])["train"] == []


def test_weights_keep_the_token_mass():
    tokens = {"big": 10000, "small": 100}
    for mode in ("none", "sqrt", "equal"):
        w = weights(tokens, mode)
        assert sum(tokens[k] * w[k] for k in tokens) == pytest.approx(10100)
    assert weights(tokens, "none") == {"big": 1.0, "small": 1.0}
    sqrt = weights(tokens, "sqrt")
    assert sqrt["small"] / sqrt["big"] == pytest.approx(10.0)
    equal = weights(tokens, "equal")
    assert tokens["small"] * equal["small"] == pytest.approx(tokens["big"] * equal["big"])


def test_featurize_drops_tokens_with_no_upos():
    ids, tags = featurize([(["o", "gato", "_"], ["DET", None, "PUNCT"])], DIM)
    assert tags == ["DET", "PUNCT"] and ids.shape == (2, 20)


ARCH_SCRIPT = Path(__file__).parents[1] / ".github" / "scripts" / "train_arch.sh"


def choose(branch, arch="", seed="", grid="false", variant="", features="", dim="", quantize=""):
    return subprocess.run([str(ARCH_SCRIPT), branch, arch, seed, grid, variant, features, dim, quantize], capture_output=True, text=True)


def test_train_branch_name_sets_arch_and_seed():
    assert choose("train-run/mlp-7", "logreg", "13").stdout.split() == ["ARCH=mlp", "SEED=7", "GRID=", "VARIANT=clean", "FEATURES=window-v1", "DIM_ARG=", "QUANTIZE_ARG="]


def test_grid_suffix_sets_grid():
    assert choose("train-run/linearsvc-3-grid").stdout.split() == ["ARCH=linearsvc", "SEED=3", "GRID=--grid", "VARIANT=clean", "FEATURES=window-v1", "DIM_ARG=", "QUANTIZE_ARG="]


@pytest.mark.parametrize("branch, grid", [("train-run/mlp-7-full", "GRID="), ("train-run/mlp-7-grid-full", "GRID=--grid")])
def test_full_suffix_sets_the_full_variant(branch, grid):
    assert choose(branch).stdout.split() == ["ARCH=mlp", "SEED=7", grid, "VARIANT=full", "FEATURES=window-v1", "DIM_ARG=", "QUANTIZE_ARG="]


def test_dispatch_variant_input():
    assert choose("dev", "mlp", "1", "false", "full").stdout.split()[3] == "VARIANT=full"


def test_dispatch_features_input():
    assert choose("dev", "mlp", "1", "false", "clean", "morph-v1").stdout.split()[4] == "FEATURES=morph-v1"


@pytest.mark.parametrize("branch, grid, variant", [
    ("train-run/mlp-7-morph", "GRID=", "VARIANT=clean"),
    ("train-run/mlp-7-grid-morph", "GRID=--grid", "VARIANT=clean"),
    ("train-run/mlp-7-full-morph", "GRID=", "VARIANT=full"),
    ("train-run/mlp-7-grid-full-morph", "GRID=--grid", "VARIANT=full")])
def test_morph_suffix_sets_morph_v1(branch, grid, variant):
    assert choose(branch).stdout.split() == ["ARCH=mlp", "SEED=7", grid, variant, "FEATURES=morph-v1", "DIM_ARG=", "QUANTIZE_ARG="]


def test_variant_clean_leaves_out_the_nd_corpora():
    import argparse
    parser = argparse.ArgumentParser()
    train_data.add_args(parser)
    clean = train_data.chosen(parser.parse_args([]))
    full = train_data.chosen(parser.parse_args(["--variant", "full"]))
    assert set(full) - set(clean) == {"cordial-sin", "cintil"}


def test_non_commercial_note_names_each_restricted_source():
    import argparse
    parser = argparse.ArgumentParser()
    train_data.add_args(parser)
    clean = train_data.restricted(train_data.chosen(parser.parse_args([])))
    full = train_data.restricted(train_data.chosen(parser.parse_args(["--variant", "full"])))
    assert clean == ["macmorpho", "tycho"]
    assert full == ["cintil", "cordial-sin", "macmorpho", "tycho"]


@pytest.mark.parametrize("seed", ["1; echo X=1", "a", "-3"])
def test_dispatch_seed_must_be_digits(seed):
    run = choose("dev", "logreg", seed)
    assert run.returncode == 1 and "must be a whole number" in run.stderr and "SEED=" not in run.stdout


def test_dispatch_inputs_and_defaults():
    assert choose("dev", "linearsvc", "5", "true").stdout.split() == ["ARCH=linearsvc", "SEED=5", "GRID=--grid", "VARIANT=clean", "FEATURES=window-v1", "DIM_ARG=", "QUANTIZE_ARG="]
    assert choose("dev").stdout.split() == ["ARCH=logreg", "SEED=13", "GRID=", "VARIANT=clean", "FEATURES=window-v1", "DIM_ARG=", "QUANTIZE_ARG="]


@pytest.mark.parametrize("branch", ["train-run/mlp-13-v2", "train-run/svm-1", "train-run/mlp",
                                    "train-run/mlp-", "train-run/mlp-1-grid-2", "train-run/mlp-grid", "train-run/mlp-1-full-grid",
                                    "train-run/mlp-1-morph-full", "train-run/mlp-1-morph-grid", "train-run/mlp-1-morph-morph"])
def test_bad_train_branch_name_fails(branch):
    run = choose(branch)
    assert run.returncode == 1 and "must be named train-run/<arch>-<seed>" in run.stderr


def run_script(tmp_path, monkeypatch, *extra):
    from train import common, sklearn_mlp
    pooled = {"bosque": {"train": EXAMPLES, "dev": [(["A", "gata", "come", "."], ["DET", "NOUN", "VERB", "PUNCT"])], "test": []}, "gsd": {"train": [], "dev": [], "test": [ex("O gato corre .")]}}
    monkeypatch.setattr(common, "build", lambda sources, seed, cap: guard(pooled, ["bosque"]))
    monkeypatch.setattr("sys.argv", ["mlp", "--dim", str(DIM), "--hidden", "8", *extra])
    monkeypatch.chdir(tmp_path)
    common.run("", "out/mlp", DIM, sklearn_mlp.candidates, sklearn_mlp.export, sklearn_mlp.fit, sklearn_mlp.add_args)


def test_default_features_are_window_v1_in_the_model_dir_name(tmp_path, monkeypatch):
    run_script(tmp_path, monkeypatch)
    config = json.loads((tmp_path / "out" / "mlp-window-v1" / "tagger.json").read_text())
    assert config["features"] == {"name": "window-v1", "params": {"dim": DIM}}


def test_morph_v1_script_round_trip(tmp_path, monkeypatch):
    pytest.importorskip("tugamorph")
    from importlib.metadata import version
    run_script(tmp_path, monkeypatch, "--features", "morph-v1")
    out = tmp_path / "out" / "mlp-morph-v1"
    config = json.loads((out / "tagger.json").read_text())
    assert config["features"] == {"name": "morph-v1", "params": {"dim": DIM}, "tugamorph": version("tugamorph")}
    tagged = OnnxTagger.load(str(out)).tag("O gato come .")
    assert [w for w, _ in tagged] == ["O", "gato", "come", "."]
    assert {t for _, t in tagged} <= set(config["labels"])


def test_lex_v1_script_round_trip(tmp_path, monkeypatch):
    pytest.importorskip("tugamorph")
    pytest.importorskip("tugalex")
    from importlib.metadata import version
    run_script(tmp_path, monkeypatch, "--features", "lex-v1")
    out = tmp_path / "out" / "mlp-lex-v1"
    config = json.loads((out / "tagger.json").read_text())
    assert config["features"] == {"name": "lex-v1", "params": {"dim": DIM},
                                  "tugamorph": version("tugamorph"), "tugalex": version("tugalex")}
    tagged = OnnxTagger.load(str(out)).tag("O gato come .")
    assert [w for w, _ in tagged] == ["O", "gato", "come", "."]


def test_dim_and_quantize_inputs_become_arguments():
    out = choose("dev", "logreg", "1", "false", "clean", "window-v1", "65536", "int16").stdout
    assert "DIM_ARG=--dim 65536" in out and "QUANTIZE_ARG=--quantize int16" in out


@pytest.mark.parametrize("dim, quantize", [("1000", "none"), ("abc", "none"), ("65536", "int8")])
def test_bad_dim_or_quantize_fails(dim, quantize):
    assert choose("dev", "logreg", "1", "false", "clean", "window-v1", dim, quantize).returncode == 1


def fit_logreg():
    ids, tags = featurize(EXAMPLES, DIM)
    return SGDClassifier(loss="log_loss", max_iter=20, tol=None, random_state=0).fit(one_hot(ids, DIM), tags), ids


def logits_of(path, ids):
    import onnxruntime as ort
    return ort.InferenceSession(str(path / "model.onnx"), providers=["CPUExecutionProvider"]).run(["logits"], {"features": ids})[0]


def test_int16_export_matches_float_logits(tmp_path):
    import onnx
    model, ids = fit_logreg()
    (tmp_path / "f").mkdir()
    (tmp_path / "q").mkdir()
    assert export_linear(model, DIM, tmp_path / "f") is None
    scale = export_linear(model, DIM, tmp_path / "q", "int16")
    assert scale == pytest.approx(np.abs(model.coef_).max() / 32767)
    table = {t.name: t for t in onnx.load(str(tmp_path / "q" / "model.onnx")).graph.initializer}["W"]
    assert table.data_type == onnx.TensorProto.INT16
    float_logits, int_logits = logits_of(tmp_path / "f", ids), logits_of(tmp_path / "q", ids)
    assert np.abs(float_logits - int_logits).max() <= scale / 2 * ids.shape[1] + 1e-5
    assert (float_logits.argmax(1) == int_logits.argmax(1)).all()


def test_int16_model_loads_in_the_engine(tmp_path):
    model, ids = fit_logreg()
    export_linear(model, DIM, tmp_path, "int16")
    labels = [str(c) for c in model.classes_]
    (tmp_path / "tagger.json").write_text(
        '{"labels": %s, "features": {"name": "window-v1", "params": {"dim": %d}}}' % (str(labels).replace("'", '"'), DIM))
    tagged = OnnxTagger.load(str(tmp_path)).tag("O gato come .")
    assert [t for _, t in tagged] == ["DET", "NOUN", "VERB", "PUNCT"]


def run_linear(tmp_path, monkeypatch, *extra):
    from train import common, sklearn_logreg
    pooled = {"bosque": {"train": EXAMPLES, "dev": [(["A", "gata", "come", "."], ["DET", "NOUN", "VERB", "PUNCT"])], "test": []}, "gsd": {"train": [], "dev": [], "test": [ex("O gato corre .")]}}
    monkeypatch.setattr(common, "build", lambda sources, seed, cap: guard(pooled, ["bosque"]))
    monkeypatch.setattr("sys.argv", ["logreg", *extra])
    monkeypatch.chdir(tmp_path)
    common.run("", "out/logreg", 2 ** 18, sklearn_logreg.candidates, export_linear)
    out = tmp_path / "out" / "logreg-window-v1"
    return out, json.loads((out / "tagger.json").read_text())


def table_rows(out):
    import onnx
    return {t.name: t for t in onnx.load(str(out / "model.onnx")).graph.initializer}["W"].dims[0]


def test_dim_option_sets_the_table_rows(tmp_path, monkeypatch):
    out, config = run_linear(tmp_path, monkeypatch, "--dim", "1024")
    assert table_rows(out) == 1024
    assert config["dim"] == 1024 and config["features"]["params"]["dim"] == 1024
    assert (config["quantize"], config["scale"]) == ("none", None)


def test_quantize_option_records_scale(tmp_path, monkeypatch):
    out, config = run_linear(tmp_path, monkeypatch, "--dim", "1024", "--quantize", "int16")
    assert config["quantize"] == "int16" and config["scale"] > 0 and config["dim"] == 1024


def test_dim_fixes_the_mlp_grid(tmp_path, monkeypatch):
    from train import sklearn_mlp
    monkeypatch.setattr("sys.argv", ["mlp"])
    args = type("A", (), {"grid": True, "dim": 2048, "dim_given": True, "hidden": 8, "seed": 0})()
    assert {dim for dim, _ in sklearn_mlp.candidates(args)} == {2048}


@pytest.mark.parametrize("extra", [("--dim", "1000"), ("--quantize", "int16")])
def test_bad_dim_or_quantize_option_exits(tmp_path, monkeypatch, extra):
    with pytest.raises(SystemExit):
        run_script(tmp_path, monkeypatch, *extra)


class FlippedSession:
    """An ORT session whose logits disagree with torch."""

    real = None

    def __init__(self, *args, **kwargs):
        self.session = self.real(*args, **kwargs)

    def run(self, names, feed):
        return [-out for out in self.session.run(names, feed)]


@pytest.mark.parametrize("script, extra", [("bilstm_chars", ["--no-morph", "--epochs", "1"]), ("crf", ["--epochs", "1"])])
def test_torch_script_keeps_tagger_json_when_parity_fails(tmp_path, monkeypatch, script, extra):
    """The labels and vocab must survive a parity failure, and a parity pass records the agreement."""
    pytest.importorskip("torch")
    import importlib
    module = importlib.import_module(f"train.{script}")
    pooled = {"bosque": {"train": EXAMPLES, "dev": [(["A", "gata", "come", "."], ["DET", "NOUN", "VERB", "PUNCT"])],
                         "test": [(["O", "gato", "come", "."], ["DET", "NOUN", "VERB", "PUNCT"])]}}
    monkeypatch.setattr(module, "build", lambda sources, seed, cap: guard(pooled, ["bosque"]))
    argv = ["x", "--out", str(tmp_path), "--threads", "1", *extra]
    monkeypatch.setattr("sys.argv", argv)
    module.main()
    config = json.loads((tmp_path / "tagger.json").read_text())
    assert config["metrics"]["onnx_torch_agreement"] in (100.0, {"bosque": 100.0})

    (tmp_path / "tagger.json").unlink()
    FlippedSession.real = module.ort.InferenceSession
    monkeypatch.setattr(module.ort, "InferenceSession", FlippedSession)
    with pytest.raises(AssertionError):
        module.main()
    config = json.loads((tmp_path / "tagger.json").read_text())
    assert config["labels"] == sorted({t for _, tags in EXAMPLES for t in tags})
    assert config["metrics"]["onnx_torch_agreement"] == {"bosque": 0.0}


def test_bilstm_crf_writes_the_viterbi_scores_the_engine_reads(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from train import bilstm_chars as module
    pooled = {"bosque": {"train": EXAMPLES, "dev": [(["A", "gata", "come", "."], ["DET", "NOUN", "VERB", "PUNCT"])],
                         "test": [(["O", "gato", "come", "."], ["DET", "NOUN", "VERB", "PUNCT"])]}}
    monkeypatch.setattr(module, "build", lambda sources, seed, cap: guard(pooled, ["bosque"]))
    monkeypatch.setattr("sys.argv", ["x", "--out", str(tmp_path), "--threads", "1", "--no-morph", "--epochs", "1",
                                     "--crf", "--word-dropout", "0.3"])
    module.main()
    config = json.loads((tmp_path / "tagger.json").read_text())
    n = len(config["labels"])
    assert config["decode"] == "viterbi"
    assert (len(config["transitions"]), len(config["transitions"][0]), len(config["start"]), len(config["end"])) == (n, n, n, n)
    assert config["trained_on"]["word_dropout"] == 0.3
    assert config["metrics"]["onnx_torch_agreement"] == {"bosque": 100.0}
    from tugatagger.onnx_engine import OnnxTagger
    assert OnnxTagger.load(str(tmp_path)).path_scores is not None


def test_bilstm_transformer_encoder_exports_and_tags_long_sentences(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from train import bilstm_chars as module
    pooled = {"bosque": {"train": EXAMPLES, "dev": [(["A", "gata", "come", "."], ["DET", "NOUN", "VERB", "PUNCT"])],
                         "test": [(["O", "gato", "come", "."], ["DET", "NOUN", "VERB", "PUNCT"])]}}
    monkeypatch.setattr(module, "build", lambda sources, seed, cap: guard(pooled, ["bosque"]))
    monkeypatch.setattr("sys.argv", ["x", "--out", str(tmp_path), "--threads", "1", "--no-morph", "--epochs", "1",
                                     "--encoder", "transformer", "--model-dim", "32", "--heads", "2", "--layers", "1",
                                     "--word-dim", "16", "--max-len", "4"])
    module.main()
    config = json.loads((tmp_path / "tagger.json").read_text())
    arch = config["trained_on"]["architecture"]
    assert (arch["encoder"], arch["model_dim"], arch["layers"], arch["heads"]) == ("transformer", 32, 1, 2)
    assert arch["params"] > 0
    assert config["metrics"]["onnx_torch_agreement"] == {"bosque": 100.0}
    from tugatagger.onnx_engine import OnnxTagger
    tagger = OnnxTagger.load(str(tmp_path))
    tagged = tagger.tag(" ".join(["O gato come a gata ."] * 5))
    assert len(tagged) == 30 and {tag for _, tag in tagged} <= set(config["labels"])


def test_nupyml_arch_names_are_train_run_branches():
    assert choose("train-run/nupyml-crf-5-grid").stdout.split()[:3] == ["ARCH=nupyml-crf", "SEED=5", "GRID=--grid"]
