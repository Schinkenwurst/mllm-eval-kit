from mllm_eval.metrics import exact_match, rouge_l, token_f1


def test_metrics_basic_behavior() -> None:
    assert exact_match("Hello World", "hello world") == 1.0
    assert token_f1("a b c", "a c") > 0.0
    assert rouge_l("cat on mat", "cat sits on mat") > 0.0
