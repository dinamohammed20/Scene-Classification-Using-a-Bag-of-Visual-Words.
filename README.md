# Scene Classification Using a Bag of Visual Words

**Course:** COM404 – Computer Vision  
**Project ID:** CV-018  
**Student:** Dina Mohammed Abdul Raheem Ahmed

## Project Description
This project implements a scene classification system using the Bag of Visual Words (BoVW) approach.

## Dataset
Intel Image Classification Dataset – Kaggle:  
https://www.kaggle.com/datasets/puneet6060/intel-image-classification

## Methodology
- Dense SIFT feature extraction
- K-Means clustering
- Bag of Visual Words histogram representation
- Linear Support Vector Machine (SVM)
- Vocabulary size comparison: K = 50, 200, 500

## Results
- K=50: 60.13%
- K=200: 67.17%
- K=500: 70.33%

**Best result:** K=500 with 70.33% accuracy.

## Project Files
The repository contains the Google Colab notebook, final report, classification results, confusion matrix, and visual word examples.
