## Yakka modellar (95% bootstrap ishonch oralig'i)

| test          | model                |     acc |   ci95_lo |   ci95_hi |     f1 |
|:--------------|:---------------------|--------:|----------:|----------:|-------:|
| test          | field_convnext       | 99.9141 |   99.8527 |   99.9754 | 0.9984 |
| test          | field_convnext_seg   | 99.4721 |   99.3125 |   99.6194 | 0.9922 |
| test          | field_effv2s         | 99.7177 |   99.5949 |   99.8281 | 0.9953 |
| test          | field_effv2s_seg     | 99.5212 |   99.3739 |   99.6685 | 0.9922 |
| test          | field_resnet50       | 99.6072 |   99.4718 |   99.7422 | 0.9939 |
| test          | efficientnetv2_s_seg | 99.6317 |   99.4967 |   99.7545 | 0.9939 |
| test          | resnet50             | 99.7177 |   99.5949 |   99.8281 | 0.9951 |
| test_plantdoc | field_convnext       | 75.0000 |   69.4915 |   80.5085 | 0.7387 |
| test_plantdoc | field_convnext_seg   | 66.5254 |   60.1695 |   72.4576 | 0.6436 |
| test_plantdoc | field_effv2s         | 69.0678 |   63.1356 |   75.0000 | 0.6821 |
| test_plantdoc | field_effv2s_seg     | 65.6780 |   59.7458 |   71.6102 | 0.6358 |
| test_plantdoc | field_resnet50       | 68.2203 |   62.2881 |   74.1525 | 0.6772 |
| test_plantdoc | efficientnetv2_s_seg | 44.4915 |   38.1356 |   50.8475 | 0.4226 |
| test_plantdoc | resnet50             | 37.7119 |   31.7797 |   44.0678 | 0.3825 |

## McNemar testi (PlantDoc)

| A                    | B                    |   A to'g'ri, B xato |   B to'g'ri, A xato |   p-qiymat |
|:---------------------|:---------------------|--------------------:|--------------------:|-----------:|
| field_convnext       | resnet50             |                  95 |                   7 |     0.0000 |
| field_resnet50       | resnet50             |                  77 |                   5 |     0.0000 |
| field_convnext       | efficientnetv2_s_seg |                  79 |                   7 |     0.0000 |
| field_effv2s         | resnet50             |                  83 |                   9 |     0.0000 |
| field_effv2s_seg     | resnet50             |                  76 |                  10 |     0.0000 |
| field_effv2s_seg     | efficientnetv2_s_seg |                  55 |                   5 |     0.0000 |
| field_effv2s         | efficientnetv2_s_seg |                  69 |                  11 |     0.0000 |
| field_convnext_seg   | resnet50             |                  88 |                  20 |     0.0000 |
| field_resnet50       | efficientnetv2_s_seg |                  69 |                  13 |     0.0000 |
| field_convnext_seg   | efficientnetv2_s_seg |                  66 |                  14 |     0.0000 |
| field_convnext       | field_effv2s_seg     |                  32 |                  10 |     0.0009 |
| field_convnext       | field_convnext_seg   |                  29 |                   9 |     0.0017 |
| field_convnext       | field_effv2s         |                  23 |                   9 |     0.0201 |
| field_convnext       | field_resnet50       |                  31 |                  15 |     0.0259 |
| efficientnetv2_s_seg | resnet50             |                  31 |                  15 |     0.0259 |
| field_effv2s         | field_effv2s_seg     |                  24 |                  16 |     0.2682 |
| field_convnext_seg   | field_effv2s         |                  22 |                  28 |     0.4799 |
| field_effv2s_seg     | field_resnet50       |                  22 |                  28 |     0.4799 |
| field_convnext_seg   | field_resnet50       |                  30 |                  34 |     0.7080 |
| field_effv2s         | field_resnet50       |                  19 |                  17 |     0.8679 |
| field_convnext_seg   | field_effv2s_seg     |                  21 |                  19 |     0.8746 |