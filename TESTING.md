# Testing

Run all tests from the project root:

```powershell
.\venv\Scripts\python.exe -m pytest -q
```

The artifact and web-app tests are skipped until the notebook has exported `artifacts/`.

## Latest run (2026-11-22)

```
80 passed in 26.43s
```

## Test inventory

### `tests/test_stage1.py`

- test_dimensions_match_official_fd001
- test_no_missing_or_duplicate_rows
- test_cycles_are_contiguous_per_engine
- test_train_rul_formula
- test_test_rul_formula
- test_engine_split_is_disjoint_and_reproducible
- test_preprocessing_fitted_on_training_engines_only
- test_feature_selection_drops_flat_sensors_and_keeps_order
- test_transform_never_uses_rul_as_feature
- test_windows_never_cross_engines
- test_left_padding_repeats_first_observation
- test_window_label_is_rul_of_final_observation
- test_last_only_returns_one_window_per_engine
- test_window_statistics_values_and_order
- test_window_statistics_match_tabular_names
- test_nasa_score_asymmetry
- test_clipping_and_metrics
- test_health_thresholds[0-CRITICAL]
- test_health_thresholds[15-CRITICAL]
- test_health_thresholds[15.01-WARNING]
- test_health_thresholds[30-WARNING]
- test_health_thresholds[30.5-NORMAL]
- test_health_thresholds[200-NORMAL]
- test_threshold_validation
- test_validation_rejects_bad_uploads
- test_validation_drops_label_columns

### `tests/test_inference.py`

- test_all_artifacts_present
- test_metadata_matches_preprocessing
- test_checksum_mismatch_is_detected
- test_prediction_shapes_and_clipping[random_forest]
- test_prediction_shapes_and_clipping[xgboost]
- test_prediction_shapes_and_clipping[cnn_lstm]
- test_prediction_shapes_and_clipping[gru]
- test_matches_notebook_test_predictions[random_forest]
- test_matches_notebook_test_predictions[xgboost]
- test_matches_notebook_test_predictions[cnn_lstm]
- test_matches_notebook_test_predictions[gru]
- test_future_rows_do_not_change_prediction
- test_label_column_cannot_reach_models
- test_unknown_cycle_and_model_rejected
- test_sample_csv_is_valid_and_unlabelled
- test_code_snapshot_matches_package
- test_thresholds_file

### `tests/test_webapp.py`

- test_passwords_are_hashed
- test_login_logout_and_bad_password
- test_register_creates_user_role_only
- test_register_validation
- test_open_redirect_blocked
- test_create_admin_command
- test_user_cannot_open_admin_pages[/admin/]
- test_user_cannot_open_admin_pages[/admin/users]
- test_user_cannot_open_admin_pages[/admin/predictions]
- test_user_cannot_post_admin_actions
- test_anonymous_redirected_to_login[/]
- test_anonymous_redirected_to_login[/datasets]
- test_anonymous_redirected_to_login[/predict]
- test_anonymous_redirected_to_login[/history]
- test_anonymous_redirected_to_login[/insights]
- test_anonymous_redirected_to_login[/admin/]
- test_admin_pages_render
- test_upload_valid_sample
- test_upload_rejects_bad_files[-empty.csv-empty]
- test_upload_rejects_bad_files[a,b\n1,2\n-bad.csv-Missing required columns]
- test_upload_rejects_bad_files[engine_id,cycle\n1,1\n-notes.txt-Only .csv]
- test_upload_rejects_non_numeric_and_duplicates
- test_other_users_dataset_is_hidden
- test_sample_csv_download
- test_dataset_page_lists_engines_lowest_rul_first
- test_app_predictions_match_notebook
- test_single_prediction_is_saved
- test_default_model_is_cnn_lstm
- test_invalid_cycle_shows_error
- test_cycles_api
- test_fleet_save_and_history_csv
- test_thresholds_change_status
- test_invalid_thresholds_rejected
- test_delete_dataset_cascades
- test_admin_role_change_and_delete_user
- test_database_constraints
- test_all_user_pages_render
