| test          | ensemble                                                              |     acc |   ci95_lo |   ci95_hi |     f1 |
|:--------------|:----------------------------------------------------------------------|--------:|----------:|----------:|-------:|
| test          | field_convnext + field_convnext_seg                                   | 99.8527 |   99.7668 |   99.9263 | 0.9973 |
| test          | field_effv2s + field_effv2s_seg                                       | 99.8036 |   99.7054 |   99.8895 | 0.9967 |
| test          | field_convnext + field_effv2s                                         | 99.9018 |   99.8281 |   99.9632 | 0.9983 |
| test          | field_convnext + field_effv2s_seg                                     | 99.8650 |   99.7790 |   99.9386 | 0.9978 |
| test          | field_convnext + field_convnext_seg + field_effv2s + field_effv2s_seg | 99.8527 |   99.7668 |   99.9263 | 0.9976 |
| test          | field_convnext + field_convnext_seg + field_effv2s                    | 99.8650 |   99.7790 |   99.9386 | 0.9978 |
| test          | field_resnet50 + field_convnext                                       | 99.8895 |   99.8159 |   99.9509 | 0.9981 |
| test_plantdoc | field_convnext + field_convnext_seg                                   | 75.0000 |   69.4915 |   80.5085 | 0.7372 |
| test_plantdoc | field_effv2s + field_effv2s_seg                                       | 72.4576 |   66.5254 |   78.3898 | 0.7013 |
| test_plantdoc | field_convnext + field_effv2s                                         | 74.5763 |   69.0678 |   80.0847 | 0.7315 |
| test_plantdoc | field_convnext + field_effv2s_seg                                     | 76.2712 |   70.7627 |   81.3559 | 0.7499 |
| test_plantdoc | field_convnext + field_convnext_seg + field_effv2s + field_effv2s_seg | 75.0000 |   69.4915 |   80.5085 | 0.7340 |
| test_plantdoc | field_convnext + field_convnext_seg + field_effv2s                    | 76.2712 |   70.7627 |   81.3559 | 0.7508 |
| test_plantdoc | field_resnet50 + field_convnext                                       | 74.5763 |   69.0678 |   80.0847 | 0.7361 |