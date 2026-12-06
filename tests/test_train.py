"""The training scripts: the in-domain rule and the ONNX export of a linear model."""
import subprocess
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("onnxruntime")
from sklearn.linear_model import SGDClassifier  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402

from train.data import in_domain, sentence_hash, sentence_key  # noqa: E402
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
    monkeypatch.setattr(common, "build", lambda treebanks, seed: (EXAMPLES, EXAMPLES, {
        "ud_release": "test", "treebanks": ["bosque"], "train_in": 3, "train_out": 3, "dropped_by_dataset": {}}))
    monkeypatch.setattr(common, "split", lambda name, part: EXAMPLES)
    monkeypatch.setattr("sys.argv", ["mlp", "--out", str(tmp_path), "--dim", str(DIM), "--hidden", "8"])
    common.run("", "unused", DIM, sklearn_mlp.candidates, sklearn_mlp.export, sklearn_mlp.fit, sklearn_mlp.add_args)
    assert OnnxTagger.load(str(tmp_path)).tag("O gato come .")[0][0] == "O"


ARCH_SCRIPT = Path(__file__).parents[1] / ".github" / "scripts" / "train_arch.sh"


def choose(branch, arch="", seed=""):
    return subprocess.run([str(ARCH_SCRIPT), branch, arch, seed], capture_output=True, text=True)


def test_train_branch_name_sets_arch_and_seed():
    assert choose("train-run/mlp-7", "logreg", "13").stdout.split() == ["ARCH=mlp", "SEED=7"]


def test_dispatch_inputs_and_defaults():
    assert choose("dev", "linearsvc", "5").stdout.split() == ["ARCH=linearsvc", "SEED=5"]
    assert choose("dev").stdout.split() == ["ARCH=logreg", "SEED=13"]


@pytest.mark.parametrize("branch", ["train-run/mlp-13-v2", "train-run/svm-1", "train-run/mlp", "train-run/mlp-"])
def test_bad_train_branch_name_fails(branch):
    run = choose(branch)
    assert run.returncode == 1 and "must be named train-run/<arch>-<seed>" in run.stderr
