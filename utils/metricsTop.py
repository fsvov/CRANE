import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report

__all__ = ['MetricsTop']

class MetricsTop():
    def __init__(self, train_mode):
        if train_mode == "regression":
            self.metrics_dict = {
                'MOSI': self.__eval_mosi_regression,
                'MOSEI': self.__eval_mosi_regression,
                'SIMS': self.__eval_sims_regression,
            }
        else:
            self.metrics_dict = {
                'MOSI': self.__eval_mosi_classification,
            }

    def __eval_mosi_classification(self, y_pred, y_true):
        """
        {
            "Negative": 0,
            "Neutral": 1,
            "Positive": 2   
        }
        """
        y_pred = y_pred.cpu().detach().numpy()
        y_true = y_true.cpu().detach().numpy()
        y_pred_3 = np.argmax(y_pred, axis=1)
        Mult_acc_3 = accuracy_score(y_pred_3, y_true)
        F1_score_3 = f1_score(y_true, y_pred_3, average='weighted')
        y_pred = np.array([[v[0], v[2]] for v in y_pred])
        y_pred_2 = np.argmax(y_pred, axis=1)
        y_true_2 = []
        for v in y_true:
            y_true_2.append(0 if v <= 1 else 1)
        y_true_2 = np.array(y_true_2)
        Has0_acc_2 = accuracy_score(y_pred_2, y_true_2)
        Has0_F1_score = f1_score(y_true_2, y_pred_2, average='weighted')
        non_zeros = np.array([i for i, e in enumerate(y_true) if e != 1])
        y_pred_2 = y_pred[non_zeros]
        y_pred_2 = np.argmax(y_pred_2, axis=1)
        y_true_2 = y_true[non_zeros]
        Non0_acc_2 = accuracy_score(y_pred_2, y_true_2)
        Non0_F1_score = f1_score(y_true_2, y_pred_2, average='weighted')

        eval_results = {
            "Has0_acc_2":  round(Has0_acc_2, 4),
            "Has0_F1_score": round(Has0_F1_score, 4),
            "Non0_acc_2":  round(Non0_acc_2, 4),
            "Non0_F1_score": round(Non0_F1_score, 4),
            "Acc_3": round(Mult_acc_3, 4),
            "F1_score_3": round(F1_score_3, 4)
        }
        return eval_results

    def __multiclass_acc(self, y_pred, y_true):
        """
        Compute the multiclass accuracy w.r.t. groundtruth

        :param preds: Float array representing the predictions, dimension (N,)
        :param truths: Float/int array representing the groundtruth classes, dimension (N,)
        :return: Classification accuracy
        """
        return np.sum(np.round(y_pred) == np.round(y_true)) / float(len(y_true))

    def map_to_class(self,val):
        if val < -2.0:
            return -3
        elif val < -1.0:
            return -2
        elif val < -0.5:
            return -1
        elif val >=-0.5 and val <= 0.5 :
            return 0
        elif val <= 1.0 and val >0.5:
            return 1
        elif val <= 2.0 and val >1:
            return 2
        else:
            return 3

    def map_to_class_sims(self, val):
        if val < -0.3:
            return -1
        elif val > 0.3:
            return 1
        elif val >= -0.3 and val <=0.3:
            return 0

    def __eval_mosi_regression(self, y_pred, y_true, exclude_zero=False):
        test_preds = y_pred.view(-1).cpu().detach().numpy()
        test_truth = y_true.view(-1).cpu().detach().numpy()

        test_preds_a7 = np.clip(test_preds, a_min=-3., a_max=3.)
        test_truth_a7 = np.clip(test_truth, a_min=-3., a_max=3.)
        test_preds_a5 = np.clip(test_preds, a_min=-2., a_max=2.)
        test_truth_a5 = np.clip(test_truth, a_min=-2., a_max=2.)
        test_preds_a3 = np.clip(test_preds, a_min=-1., a_max=1.)
        test_truth_a3 = np.clip(test_truth, a_min=-1., a_max=1.)

        mae = np.mean(np.absolute(test_preds - test_truth)).astype(np.float64)
        corr = np.corrcoef(test_preds, test_truth)[0][1]
        mult_a7 = self.__multiclass_acc(test_preds_a7, test_truth_a7)
        mult_a5 = self.__multiclass_acc(test_preds_a5, test_truth_a5)
        mult_a3 = self.__multiclass_acc(test_preds_a3, test_truth_a3)
        
        non_zeros = np.array([i for i, e in enumerate(test_truth) if e != 0])
        non_zeros_binary_truth = (test_truth[non_zeros] > 0)
        non_zeros_binary_preds = (test_preds[non_zeros] > 0)

        non_zeros_acc2 = accuracy_score(non_zeros_binary_preds, non_zeros_binary_truth)
        non_zeros_f1_score = f1_score(non_zeros_binary_truth, non_zeros_binary_preds, average='weighted')

        binary_truth = (test_truth >= 0)
        binary_preds = (test_preds >= 0)
        acc2 = accuracy_score(binary_preds, binary_truth)
        f_score = f1_score(binary_truth, binary_preds, average='weighted')
        eval_results = {
            "Has0_acc_2": round(acc2, 4),
            "Has0_F1_score": round(f_score, 4),
            "Non0_acc_2": round(non_zeros_acc2, 4),
            "Non0_F1_score": round(non_zeros_f1_score, 4),
            "Mult_acc_5": round(mult_a5, 4),
            "Mult_acc_7": round(mult_a7, 4),
            "MAE": round(mae, 4),
            "Corr": round(corr, 4)
        }
        return eval_results

    def __eval_sims_regression(self, y_pred, y_true, exclude_zero=False):
        test_preds = y_pred.view(-1).cpu().detach().numpy()
        test_truth = y_true.view(-1).cpu().detach().numpy()

        test_preds_a1 = np.clip(test_preds, a_min=-1., a_max=1.)
        test_truth_a1 = np.clip(test_truth, a_min=-1., a_max=1.)

        mae = np.mean(np.abs(test_preds - test_truth)).astype(np.float64)
        corr = np.corrcoef(test_preds, test_truth)[0][1]

        bin_true_2 = (test_truth_a1 > 0).astype(int)
        bin_pred_2 = (test_preds_a1 > 0).astype(int)
        acc2 = accuracy_score(bin_true_2, bin_pred_2)
        f1_2 = f1_score(bin_true_2, bin_pred_2, average='weighted')

        yt3 = np.zeros_like(test_truth)
        yt3[test_truth < -0.1] = -1
        yt3[test_truth > 0.1] = 1
        yp3 = np.zeros_like(test_preds)
        yp3[test_preds < -0.1] = -1
        yp3[test_preds > 0.1] = 1
        acc3 = accuracy_score(yt3, yp3)

        yt5 = np.zeros_like(test_truth)
        yt5[test_truth < -0.7] = -2
        yt5[(test_truth >= -0.7) & (test_truth < -0.1)] = -1
        yt5[(test_truth > 0.1) & (test_truth <= 0.7)] = 1
        yt5[test_truth > 0.7] = 2
        yp5 = np.zeros_like(test_preds)
        yp5[test_preds < -0.7] = -2
        yp5[(test_preds >= -0.7) & (test_preds < -0.1)] = -1
        yp5[(test_preds > 0.1) & (test_preds <= 0.7)] = 1
        yp5[test_preds > 0.7] = 2
        acc5 = accuracy_score(yt5, yp5)

        non_zeros = np.array([i for i, e in enumerate(test_truth) if e != 0])
        non_zeros_binary_truth = (test_truth[non_zeros] > 0)
        non_zeros_binary_preds = (test_preds[non_zeros] > 0)
        non0_acc2 = accuracy_score(non_zeros_binary_preds, non_zeros_binary_truth)
        non0_f1 = f1_score(non_zeros_binary_truth, non_zeros_binary_preds,
                           average='weighted', zero_division=0)

        return {
            "Has0_acc_2": round(acc2, 4),
            "Has0_F1_score": round(f1_2, 4),
            "Non0_acc_2": round(non0_acc2, 4),
            "Non0_F1_score": round(non0_f1, 4),
            "Mult_acc_3": round(acc3, 4),
            "Mult_acc_5": round(acc5, 4),
            "MAE": round(mae, 4),
            "Corr": round(corr, 4),
        }

    def getMetics(self, datasetName):
        return self.metrics_dict[datasetName.upper()]

class ConformalMetrics:
    @staticmethod
    def format_results(y_true, y_pred, lower, upper, alpha, label=""):
        from utils.conformal import (
            compute_coverage,
            compute_interval_width,
            compute_interval_score,
        )
        yt = np.asarray(y_true).flatten()
        lo = np.asarray(lower).flatten()
        up = np.asarray(upper).flatten()
        cov = compute_coverage(yt, lo, up)
        avg_w, med_w = compute_interval_width(lo, up)
        score = compute_interval_score(yt, lo, up, alpha)
        tag = f" [{label}]" if label else ""
        return (
            f"α={alpha:.2f}{tag}: "
            f"Coverage={cov:.4f}  "
            f"Avg_Width={avg_w:.4f}  "
            f"Med_Width={med_w:.4f}  "
            f"Interval_Score={score:.4f}"
        )

    @staticmethod
    def format_conditional_sentiment(y_true, y_pred, lower, upper, neutral_thr=0.0):
        from utils.conformal import conditional_coverage_by_sentiment
        results = conditional_coverage_by_sentiment(
            y_true, y_pred, lower, upper, neutral_thr=neutral_thr)
        lines = []
        def _fmt(value):
            return "N/A" if np.isnan(value) else f"{value:.4f}"
        for label, info in results.items():
            lines.append(
                f"  {label:<10}  Count={info['count']:>4}  "
                f"Coverage={_fmt(info['coverage']):>6}  "
                f"Avg_Width={_fmt(info['avg_width']):>6}"
            )
        return "\n".join(lines)

    @staticmethod
    def format_conditional_bucket(y_pred, y_true, lower, upper, label_range=3.0):
        from utils.conformal import conditional_coverage_by_bucket
        results = conditional_coverage_by_bucket(y_pred, y_true, lower, upper, label_range)
        lines = []
        def _fmt(value):
            return "N/A" if np.isnan(value) else f"{value:.4f}"
        for label, info in results.items():
            lines.append(
                f"  {label:<10}  Count={info['count']:>4}  "
                f"Coverage={_fmt(info['coverage']):>6}  "
                f"Avg_Width={_fmt(info['avg_width']):>6}"
            )
        return "\n".join(lines)
