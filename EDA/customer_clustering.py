"""Compatibility alias for historical fitted_pipeline.joblib files.

New training and prediction use ``segmentation_pipeline``. Joblib resolves older
``EDA.customer_clustering.BehaviorPreprocessor`` references through this module.
"""

from segmentation_pipeline.preprocessing import BehaviorPreprocessor
