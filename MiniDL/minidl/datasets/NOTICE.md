# Optical Recognition of Handwritten Digits

Creators: E. Alpaydin and C. Kaynak (1998).
Source: UCI Machine Learning Repository, DOI https://doi.org/10.24432/C50P49
Dataset page: https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits
License: Creative Commons Attribution 4.0 International
License text: https://creativecommons.org/licenses/by/4.0/

This package includes the 1797-example, 8x8 subset distributed with
scikit-learn's load_digits dataset. The stored pixels are converted to
float64 and divided by 16. At runtime the image loader repeats each pixel
along each spatial axis to obtain 16x16 images and makes a seeded,
class-stratified training/holdout split. These modifications were made
for the MiniDL teaching example. The dataset's license is independent
of MiniDL's MIT source-code license.
