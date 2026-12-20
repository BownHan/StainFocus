"""Paired metrics with explicit empty-mask conventions; no training imports."""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def counts(prediction, target):
    p, y = np.asarray(prediction, bool), np.asarray(target, bool)
    tp = int((p & y).sum())
    ps, ys = int(p.sum()), int(y.sum())
    return dict(tp=tp, predicted_pixels=ps, target_pixels=ys,
                dice=2*tp/(ps+ys) if ps+ys else 1.,
                iou=tp/(ps+ys-tp) if ps+ys-tp else 1.,
                empty_prediction=ps == 0, lesion_positive=ys > 0,
                predicted_fraction=ps/p.size)


def scores(frame, task):
    if task == 'classification':
        return {'AUROC':float(roc_auc_score(frame.label, frame.probability)),
                'AUPRC':float(average_precision_score(frame.label, frame.probability))}
    positives = frame[frame.lesion_positive]
    negatives = frame[~frame.lesion_positive]
    return {'Dice':float(frame.dice.mean()), 'IoU':float(frame.iou.mean()),
            'positive_Dice':float(positives.dice.mean()) if len(positives) else None,
            'positive_IoU':float(positives.iou.mean()) if len(positives) else None,
            'empty_prediction_rate':float(frame.empty_prediction.mean()),
            'empty_target_false_positive_rate':float((~negatives.empty_prediction).mean()) if len(negatives) else None,
            'mean_predicted_fraction':float(frame.predicted_fraction.mean())}
