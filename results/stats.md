## Yakka modellar (95% bootstrap ishonch oralig'i)

| test          | model                |     acc |   ci95_lo |   ci95_hi |     f1 |
|:--------------|:---------------------|--------:|----------:|----------:|-------:|
| test          | vgg16                | 99.7790 |   99.6685 |   99.8772 | 0.9968 |
| test          | resnet50             | 99.7177 |   99.5949 |   99.8281 | 0.9951 |
| test          | mobilenetv3          | 99.7668 |   99.6563 |   99.8650 | 0.9964 |
| test          | efficientnet_b0      | 99.8159 |   99.7177 |   99.9018 | 0.9965 |
| test          | efficientnetv2_s     | 99.7790 |   99.6685 |   99.8772 | 0.9960 |
| test          | convnext_tiny        | 99.9141 |   99.8527 |   99.9754 | 0.9980 |
| test          | swin_tiny            | 99.8895 |   99.8159 |   99.9509 | 0.9978 |
| test          | vit_small            | 99.8650 |   99.7790 |   99.9386 | 0.9975 |
| test          | hybrid               | 99.9141 |   99.8527 |   99.9754 | 0.9981 |
| test          | hybrid_seg           | 99.6440 |   99.5090 |   99.7668 | 0.9940 |
| test          | hybrid_noatt_seg     | 99.6808 |   99.5581 |   99.8036 | 0.9948 |
| test          | hybrid_swin_seg      | 99.6563 |   99.5212 |   99.7790 | 0.9940 |
| test          | hybrid_lite_seg      | 99.5949 |   99.4476 |   99.7177 | 0.9940 |
| test          | efficientnetv2_s_seg | 99.6317 |   99.4967 |   99.7545 | 0.9939 |
| test          | convnext_tiny_seg    | 99.7054 |   99.5826 |   99.8159 | 0.9948 |
| test_plantdoc | vgg16                | 28.3898 |   22.4576 |   34.3220 | 0.2728 |
| test_plantdoc | resnet50             | 37.7119 |   31.7797 |   44.0678 | 0.3825 |
| test_plantdoc | mobilenetv3          | 34.3220 |   28.3898 |   40.2542 | 0.3338 |
| test_plantdoc | efficientnet_b0      | 34.3220 |   28.3898 |   40.6780 | 0.3248 |
| test_plantdoc | efficientnetv2_s     | 35.1695 |   29.2373 |   41.5254 | 0.3432 |
| test_plantdoc | convnext_tiny        | 36.0169 |   30.0847 |   41.9492 | 0.3455 |
| test_plantdoc | swin_tiny            | 36.4407 |   30.0847 |   42.3835 | 0.3477 |
| test_plantdoc | vit_small            | 33.8983 |   27.9661 |   39.8305 | 0.3181 |
| test_plantdoc | hybrid               | 39.4068 |   33.0508 |   45.7627 | 0.3737 |
| test_plantdoc | hybrid_seg           | 38.5593 |   32.2034 |   44.9153 | 0.3611 |
| test_plantdoc | hybrid_noatt_seg     | 38.1356 |   32.2034 |   44.0784 | 0.3647 |
| test_plantdoc | hybrid_swin_seg      | 36.0169 |   30.0847 |   41.9492 | 0.3272 |
| test_plantdoc | hybrid_lite_seg      | 35.1695 |   29.2373 |   41.1017 | 0.3244 |
| test_plantdoc | efficientnetv2_s_seg | 44.4915 |   38.1356 |   50.8475 | 0.4226 |
| test_plantdoc | convnext_tiny_seg    | 38.5593 |   32.2034 |   44.4915 | 0.3665 |

## McNemar testi (PlantDoc)

| A                    | B                    |   A to'g'ri, B xato |   B to'g'ri, A xato |   p-qiymat |
|:---------------------|:---------------------|--------------------:|--------------------:|-----------:|
| vgg16                | efficientnetv2_s_seg |                  12 |                  50 |     0.0000 |
| vgg16                | hybrid               |                  12 |                  38 |     0.0003 |
| hybrid_lite_seg      | efficientnetv2_s_seg |                   7 |                  29 |     0.0003 |
| efficientnet_b0      | efficientnetv2_s_seg |                  14 |                  38 |     0.0012 |
| vit_small            | efficientnetv2_s_seg |                  16 |                  41 |     0.0013 |
| vgg16                | hybrid_seg           |                  15 |                  39 |     0.0015 |
| mobilenetv3          | efficientnetv2_s_seg |                  17 |                  41 |     0.0022 |
| efficientnetv2_s     | efficientnetv2_s_seg |                  14 |                  36 |     0.0026 |
| vgg16                | convnext_tiny_seg    |                  19 |                  43 |     0.0032 |
| hybrid_swin_seg      | efficientnetv2_s_seg |                  12 |                  32 |     0.0037 |
| vgg16                | hybrid_noatt_seg     |                  18 |                  41 |     0.0038 |
| vgg16                | resnet50             |                  16 |                  38 |     0.0038 |
| vgg16                | swin_tiny            |                  13 |                  32 |     0.0066 |
| convnext_tiny        | efficientnetv2_s_seg |                  17 |                  37 |     0.0091 |
| vgg16                | convnext_tiny        |                  14 |                  32 |     0.0114 |
| swin_tiny            | efficientnetv2_s_seg |                  17 |                  36 |     0.0127 |
| vgg16                | hybrid_swin_seg      |                  19 |                  37 |     0.0222 |
| resnet50             | efficientnetv2_s_seg |                  15 |                  31 |     0.0259 |
| hybrid_noatt_seg     | efficientnetv2_s_seg |                  14 |                  29 |     0.0315 |
| vgg16                | efficientnetv2_s     |                  17 |                  33 |     0.0328 |
| efficientnetv2_s_seg | convnext_tiny_seg    |                  28 |                  14 |     0.0436 |
| vgg16                | hybrid_lite_seg      |                  20 |                  36 |     0.0440 |
| hybrid_seg           | efficientnetv2_s_seg |                  16 |                  30 |     0.0541 |
| vgg16                | mobilenetv3          |                  16 |                  30 |     0.0541 |
| vit_small            | hybrid               |                  14 |                  27 |     0.0596 |
| vgg16                | efficientnet_b0      |                  18 |                  32 |     0.0649 |
| vgg16                | vit_small            |                  16 |                  29 |     0.0725 |
| mobilenetv3          | hybrid               |                  15 |                  27 |     0.0884 |
| efficientnet_b0      | hybrid               |                  16 |                  28 |     0.0961 |
| hybrid               | efficientnetv2_s_seg |                  18 |                  30 |     0.1114 |
| efficientnetv2_s     | hybrid               |                  15 |                  25 |     0.1539 |
| convnext_tiny        | hybrid               |                  10 |                  18 |     0.1849 |
| vit_small            | hybrid_seg           |                  25 |                  36 |     0.2000 |
| vit_small            | convnext_tiny_seg    |                  25 |                  36 |     0.2000 |
| efficientnet_b0      | hybrid_seg           |                  21 |                  31 |     0.2116 |
| resnet50             | vit_small            |                  26 |                  17 |     0.2221 |
| efficientnet_b0      | convnext_tiny_seg    |                  23 |                  33 |     0.2288 |
| mobilenetv3          | convnext_tiny_seg    |                  23 |                  33 |     0.2288 |
| hybrid               | hybrid_lite_seg      |                  33 |                  23 |     0.2288 |
| mobilenetv3          | hybrid_seg           |                  24 |                  34 |     0.2370 |
| resnet50             | mobilenetv3          |                  22 |                  14 |     0.2430 |
| resnet50             | efficientnet_b0      |                  23 |                  15 |     0.2559 |
| vit_small            | hybrid_noatt_seg     |                  28 |                  38 |     0.2678 |
| hybrid_seg           | hybrid_lite_seg      |                  27 |                  19 |     0.3020 |
| hybrid_lite_seg      | convnext_tiny_seg    |                  19 |                  27 |     0.3020 |
| swin_tiny            | hybrid               |                  14 |                  21 |     0.3105 |
| efficientnet_b0      | hybrid_noatt_seg     |                  27 |                  36 |     0.3135 |
| mobilenetv3          | hybrid_noatt_seg     |                  27 |                  36 |     0.3135 |
| hybrid_seg           | hybrid_swin_seg      |                  16 |                  10 |     0.3269 |
| efficientnetv2_s     | hybrid_seg           |                  22 |                  30 |     0.3317 |
| efficientnetv2_s     | convnext_tiny_seg    |                  23 |                  31 |     0.3409 |
| hybrid               | hybrid_swin_seg      |                  33 |                  25 |     0.3581 |
| hybrid_swin_seg      | convnext_tiny_seg    |                  12 |                  18 |     0.3616 |
| hybrid_noatt_seg     | hybrid_lite_seg      |                  26 |                  19 |     0.3713 |
| swin_tiny            | vit_small            |                  20 |                  14 |     0.3915 |
| hybrid_noatt_seg     | hybrid_swin_seg      |                  16 |                  11 |     0.4421 |
| efficientnetv2_s     | hybrid_noatt_seg     |                  27 |                  34 |     0.4426 |
| resnet50             | efficientnetv2_s     |                  25 |                  19 |     0.4514 |
| resnet50             | hybrid_lite_seg      |                  28 |                  22 |     0.4799 |
| convnext_tiny        | convnext_tiny_seg    |                  23 |                  29 |     0.4885 |
| convnext_tiny        | hybrid_seg           |                  24 |                  30 |     0.4966 |
| convnext_tiny        | vit_small            |                  21 |                  16 |     0.5114 |
| efficientnet_b0      | swin_tiny            |                  17 |                  22 |     0.5224 |
| mobilenetv3          | swin_tiny            |                  18 |                  23 |     0.5327 |
| swin_tiny            | hybrid_seg           |                  23 |                  28 |     0.5758 |
| swin_tiny            | convnext_tiny_seg    |                  24 |                  29 |     0.5831 |
| convnext_tiny        | hybrid_noatt_seg     |                  26 |                  31 |     0.5966 |
| vit_small            | hybrid_swin_seg      |                  27 |                  32 |     0.6029 |
| mobilenetv3          | convnext_tiny        |                  20 |                  24 |     0.6516 |
| resnet50             | hybrid               |                  21 |                  25 |     0.6587 |
| efficientnet_b0      | convnext_tiny        |                  21 |                  25 |     0.6587 |
| resnet50             | convnext_tiny        |                  26 |                  22 |     0.6655 |
| efficientnet_b0      | hybrid_swin_seg      |                  23 |                  27 |     0.6718 |
| resnet50             | hybrid_swin_seg      |                  28 |                  24 |     0.6778 |
| mobilenetv3          | hybrid_swin_seg      |                  25 |                  29 |     0.6835 |
| swin_tiny            | hybrid_noatt_seg     |                  26 |                  30 |     0.6889 |
| efficientnetv2_s     | vit_small            |                  19 |                  16 |     0.7359 |
| efficientnetv2_s     | swin_tiny            |                  19 |                  22 |     0.7552 |
| resnet50             | swin_tiny            |                  24 |                  21 |     0.7660 |
| vit_small            | hybrid_lite_seg      |                  24 |                  27 |     0.7798 |
| swin_tiny            | hybrid_lite_seg      |                  27 |                  24 |     0.7798 |
| hybrid               | hybrid_noatt_seg     |                  29 |                  26 |     0.7877 |
| mobilenetv3          | efficientnetv2_s     |                  17 |                  19 |     0.8679 |
| efficientnet_b0      | efficientnetv2_s     |                  17 |                  19 |     0.8679 |
| hybrid_swin_seg      | hybrid_lite_seg      |                  21 |                  19 |     0.8746 |
| efficientnetv2_s     | convnext_tiny        |                  19 |                  21 |     0.8746 |
| efficientnet_b0      | hybrid_lite_seg      |                  23 |                  25 |     0.8854 |
| resnet50             | hybrid_seg           |                  24 |                  26 |     0.8877 |
| hybrid               | convnext_tiny_seg    |                  27 |                  25 |     0.8899 |
| mobilenetv3          | hybrid_lite_seg      |                  26 |                  28 |     0.8919 |
| hybrid               | hybrid_seg           |                  28 |                  26 |     0.8919 |
| convnext_tiny        | hybrid_lite_seg      |                  28 |                  26 |     0.8919 |
| efficientnetv2_s     | hybrid_swin_seg      |                  28 |                  30 |     0.8957 |
| resnet50             | convnext_tiny_seg    |                  29 |                  31 |     0.8974 |
| mobilenetv3          | efficientnet_b0      |                  15 |                  15 |     1.0000 |
| resnet50             | hybrid_noatt_seg     |                  29 |                  30 |     1.0000 |
| convnext_tiny        | swin_tiny            |                  15 |                  16 |     1.0000 |
| efficientnetv2_s     | hybrid_lite_seg      |                  23 |                  23 |     1.0000 |
| efficientnet_b0      | vit_small            |                  21 |                  20 |     1.0000 |
| mobilenetv3          | vit_small            |                  22 |                  21 |     1.0000 |
| hybrid_seg           | convnext_tiny_seg    |                  11 |                  11 |     1.0000 |
| hybrid_seg           | hybrid_noatt_seg     |                   9 |                   8 |     1.0000 |
| convnext_tiny        | hybrid_swin_seg      |                  27 |                  27 |     1.0000 |
| swin_tiny            | hybrid_swin_seg      |                  25 |                  24 |     1.0000 |
| hybrid_noatt_seg     | convnext_tiny_seg    |                  10 |                  11 |     1.0000 |