"""Compatibility alias for historical fitted_pipeline.joblib files.

New training and prediction use ``segmentation``. Joblib still resolves older
``EDA.customer_clustering.BehaviorPreprocessor`` references through this module.
"""

from segmentation.preprocessing import BehaviorPreprocessor
