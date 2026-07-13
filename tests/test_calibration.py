import numpy as np
from neuroseek.retrieval.calibration import ConfidenceCalibrator, fit_fusion_weights


def test_calibration_and_learnable_fusion_weights():
    calibrator = ConfidenceCalibrator().fit([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
    assert calibrator.predict(0.9) > calibrator.predict(0.1)
    features = np.asarray([[1, 0], [0.8, 0.1], [0, 1], [0.1, 0.8]], dtype=np.float32)
    weights = fit_fusion_weights(features, np.asarray([1, 1, 0, 0]), iterations=100)
    assert weights[0] > weights[1]
    assert np.isclose(weights.sum(), 1.0)
