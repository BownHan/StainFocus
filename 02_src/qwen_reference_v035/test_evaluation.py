"""Offline checks for response rejection and group bootstrap metrics."""
from complete import checked_answer
from evaluate import metrics
from inference import MODEL


def test_invalid():
    for content in ("Cannot answer", "", "A or B"):
        raw = dict(model=MODEL,choices=[dict(finish_reason="stop",message=dict(content=content))])
        assert checked_answer(raw, "B")=={"unavailable":"invalid_answer"}


def test_metrics():
    labels = {0:(1,"x"),1:(1,"x"),2:(0,"y"),3:(0,"z")}
    result = metrics(list(labels),labels,{0:0.7,1:0.5,2:0.5,3:0.1})
    assert result["groups"]==3 and result["n"]==4
    assert (result["tp"],result["fn"],result["tn"],result["fp"])==(2,0,1,1)
    assert result["AUROC"]==0.875 and abs(result["AUPRC"]-5/6)<1e-9
    assert 0<result["draws"]<5000
    assert result["AUROC_CI"][0]<=0.875<=result["AUROC_CI"][1]


if __name__=="__main__":
    test_invalid()
    test_metrics()
    print("PASS invalid responses, repeated groups, ties, threshold and single-class draws")
