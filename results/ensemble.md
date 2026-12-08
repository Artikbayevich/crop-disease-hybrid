| test          | ensemble                                                                                  |     acc |   ci95_lo |   ci95_hi |     f1 |
|:--------------|:------------------------------------------------------------------------------------------|--------:|----------:|----------:|-------:|
| test          | efficientnetv2_s_seg + convnext_tiny_seg                                                  | 99.7299 |   99.6072 |   99.8404 | 0.9953 |
| test          | efficientnetv2_s_seg + hybrid_seg                                                         | 99.6563 |   99.5212 |   99.7790 | 0.9940 |
| test          | efficientnetv2_s_seg + convnext_tiny_seg + hybrid_seg                                     | 99.7299 |   99.6072 |   99.8404 | 0.9953 |
| test          | efficientnetv2_s_seg + hybrid                                                             | 99.9263 |   99.8650 |   99.9754 | 0.9984 |
| test          | hybrid + hybrid_seg                                                                       | 99.8895 |   99.8159 |   99.9509 | 0.9979 |
| test          | efficientnetv2_s_seg + convnext_tiny_seg + hybrid_seg + hybrid_swin_seg + hybrid_lite_seg | 99.7054 |   99.5826 |   99.8159 | 0.9947 |
| test          | efficientnetv2_s + convnext_tiny                                                          | 99.9263 |   99.8650 |   99.9754 | 0.9983 |
| test_plantdoc | efficientnetv2_s_seg + convnext_tiny_seg                                                  | 43.2203 |   36.8644 |   49.5763 | 0.4036 |
| test_plantdoc | efficientnetv2_s_seg + hybrid_seg                                                         | 41.9492 |   35.5932 |   48.3051 | 0.3997 |
| test_plantdoc | efficientnetv2_s_seg + convnext_tiny_seg + hybrid_seg                                     | 41.9492 |   35.5932 |   47.8814 | 0.3971 |
| test_plantdoc | efficientnetv2_s_seg + hybrid                                                             | 43.6441 |   37.2881 |   50.0000 | 0.4043 |
| test_plantdoc | hybrid + hybrid_seg                                                                       | 41.5254 |   35.1695 |   47.8814 | 0.3884 |
| test_plantdoc | efficientnetv2_s_seg + convnext_tiny_seg + hybrid_seg + hybrid_swin_seg + hybrid_lite_seg | 41.9492 |   35.5932 |   47.8919 | 0.3988 |
| test_plantdoc | efficientnetv2_s + convnext_tiny                                                          | 38.5593 |   32.2034 |   44.5021 | 0.3710 |