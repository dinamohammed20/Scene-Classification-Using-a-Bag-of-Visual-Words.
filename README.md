# Scene Classification Using a Bag of Visual Words (BoVW)

## COM404 – Computer Vision Project

**Project Code:** CV-018  
**Student:** Dina Mohammed Abdul Raheem Ahmed  
**Course:** Computer Vision (COM404)  
**Programming Language:** Python  
**Repository:** [Scene Classification Using a Bag of Visual Words](https://github.com/dinamohammed20/Scene-Classification-Using-a-Bag-of-Visual-Words.)

---

## 1. Abstract

This project presents an image scene classification system based on the Bag of Visual Words (BoVW) approach. The objective is to classify natural and urban scene images into six categories using local visual features and machine learning techniques.

The proposed system uses Dense Scale-Invariant Feature Transform (Dense SIFT) to extract local image descriptors. K-Means clustering is then applied to construct a visual vocabulary. Each image is represented as a normalized histogram of visual words, which is used as input to a Linear Support Vector Machine (Linear SVM) classifier.

Three visual vocabulary sizes (K = 50, 200, and 500) are evaluated to investigate their effect on classification performance. The best result is obtained using a vocabulary size of K = 500, achieving an accuracy of 70.33%.

---

## 2. Introduction

Scene classification is an important task in computer vision. It involves identifying the semantic category of an image based on its visual content.

Unlike object classification, scene classification considers the overall visual characteristics of an environment, including textures, structures, and spatial patterns.

The purpose of this project is to implement and evaluate a classical computer vision pipeline using local feature extraction, visual vocabulary construction, and supervised machine learning.

The six scene categories considered are:

- Buildings
- Forest
- Glacier
- Mountain
- Sea
- Street

---

## 3. Problem Statement

The main problem addressed in this project is the automatic classification of scene images into predefined categories.

The system receives an input image and predicts its corresponding scene category based on extracted visual features.

The main objectives are:

1. Extract meaningful local visual features from images.
2. Construct a visual vocabulary using K-Means clustering.
3. Represent images using Bag of Visual Words histograms.
4. Train a Linear SVM classifier.
5. Compare different visual vocabulary sizes.
6. Evaluate classification performance using standard metrics.

---

## 4. Dataset Description

The project uses the Intel Image Classification dataset, obtained from Kaggle.

The dataset contains images representing six scene categories.

### Dataset Classes

| Class | Description |
|---|---|
| Buildings | Images of buildings and urban structures |
| Forest | Images of forest environments |
| Glacier | Images of glaciers and icy landscapes |
| Mountain | Images of mountain environments |
| Sea | Images of sea and coastal scenes |
| Street | Images of streets and urban environments |

### Experimental Dataset Configuration

| Parameter | Value |
|---|---:|
| Training images | 3,000 |
| Testing images | 3,000 |
| Training images per class | 500 |
| Number of classes | 6 |
| Image size | 150 × 150 pixels |

The experiment uses a balanced subset of 500 training images per class and 3,000 testing images.

**Dataset source:** Intel Image Classification Dataset – Kaggle.

Dataset files are not included in this repository because of their size. Users should obtain the dataset separately and arrange its folders according to the project configuration.

---

## 5. Methodology

The proposed system consists of the following main stages:

### 5.1 Image Preprocessing

Images are loaded from the dataset directories and resized to 150 × 150 pixels.

The images are converted into a consistent format before feature extraction.

### 5.2 Dense SIFT Feature Extraction

Dense Scale-Invariant Feature Transform (Dense SIFT) is used to extract local visual descriptors.

Instead of detecting only selected keypoints, Dense SIFT extracts descriptors from regularly distributed image locations.

Each SIFT descriptor represents a local image region using a 128-dimensional feature vector.

The resulting descriptor matrix in the experiment has the shape:

`(150000, 128)`

### 5.3 Visual Vocabulary Construction

K-Means clustering is used to group similar local descriptors into visual clusters.

Each cluster center represents a visual word, and all cluster centers form the visual vocabulary.

Three vocabulary sizes are evaluated:

- K = 50
- K = 200
- K = 500

### 5.4 Bag of Visual Words Representation

Each image is represented by a histogram describing the frequency of visual words appearing in that image.

The resulting histogram provides a fixed-length feature representation suitable for machine learning classification.

The histograms are L1-normalized before classification.

### 5.5 Linear SVM Classification

A Linear Support Vector Machine (Linear SVM) is used as the classification algorithm.

The classifier learns decision boundaries between the six scene categories using the BoVW histogram features.

The classifier is trained and evaluated for each visual vocabulary size.

---

## 6. Experimental Setup

The experiments compare three different visual vocabulary sizes while maintaining the same dataset configuration and classification approach.

### Parameters

| Parameter | Configuration |
|---|---|
| Feature extraction | Dense SIFT |
| Descriptor dimension | 128 |
| Vocabulary algorithm | K-Means |
| Vocabulary sizes | 50, 200, 500 |
| Image representation | BoVW histogram |
| Normalization | L1 normalization |
| Classifier | Linear SVM |
| Number of classes | 6 |
| Random state | 42 |

The execution time recorded for the experiment was approximately 13.71 minutes.

---

## 7. Results and Performance Evaluation

The classification accuracy obtained for each vocabulary size is presented below.

### 7.1 Accuracy Comparison

| Vocabulary Size | Accuracy |
|---|---:|
| K = 50 | 60.13% |
| K = 200 | 67.17% |
| K = 500 | 70.33% |

The results show an improvement in classification accuracy as the visual vocabulary size increases.

The best performance is achieved with K = 500.

### 7.2 Classification Report

The following table presents the classification performance for the best configuration (K = 500).

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Buildings | 0.74 | 0.68 | 0.71 |
| Forest | 0.73 | 0.89 | 0.80 |
| Glacier | 0.60 | 0.67 | 0.63 |
| Mountain | 0.68 | 0.63 | 0.65 |
| Sea | 0.74 | 0.69 | 0.72 |
| Street | 0.77 | 0.67 | 0.72 |
| **Macro Average** | **0.71** | **0.71** | **0.70** |
| **Weighted Average** | **0.71** | **0.70** | **0.70** |

### 7.3 Evaluation Metrics

The system is evaluated using the following metrics:

- **Accuracy:** Measures the proportion of correctly classified images.
- **Precision:** Measures how many images predicted as a particular class belong to that class.
- **Recall:** Measures how many actual images of a class are correctly identified.
- **F1-Score:** Represents the harmonic mean of precision and recall.
- **Confusion Matrix:** Shows the relationship between actual and predicted classes.

### 7.4 Results Interpretation

The experimental results indicate that increasing the vocabulary size from 50 to 500 improves the overall classification accuracy.

The Forest category achieves the highest recall (0.89), indicating that most forest images are correctly identified.

The Glacier category has a comparatively lower F1-score (0.63), suggesting that distinguishing glacier scenes from visually similar landscape categories remains challenging.

The results demonstrate that the size of the visual vocabulary has an important influence on the performance of the BoVW representation.

---

## 8. Repository Structure

The repository contains the implementation, experiment outputs, and project documentation.

```text
Scene-Classification-Using-a-Bag-of-Visual-Words/
│
├── README.md
├── README_ACADEMIC.md
├── COM404_CV018_Google_Colab.ipynb
├── CV018_Final_Report_v2.pdf
├── requirements.txt
├── main.py
│
├── classifier.py
├── config.py
├── data_loader.py
├── evaluation.py
├── feature_extraction.py
├── visual_vocabulary.py
├── visualization.py
│
├── accuracy_comparison.png
├── confusion_matrix.png
├── metrics.json
├── results_table.csv
└── visual_words_examples.png
```

**Note:** The Python modules are shown at the repository root according to the uploaded file list. If they are moved into a `src/` directory, the import paths and execution instructions should be updated accordingly.

### Main Files

| File | Purpose |
|---|---|
| `main.py` | Main execution script |
| `config.py` | Project configuration |
| `data_loader.py` | Dataset loading |
| `feature_extraction.py` | Dense SIFT feature extraction |
| `visual_vocabulary.py` | Visual vocabulary construction |
| `classifier.py` | Linear SVM classifier |
| `evaluation.py` | Performance evaluation |
| `visualization.py` | Results visualization |
| `COM404_CV018_Google_Colab.ipynb` | Google Colab implementation |
| `requirements.txt` | Required Python libraries |

---

## 9. Installation and Requirements

The project is implemented using Python and commonly used computer vision and machine learning libraries.

The main dependencies include:

- NumPy
- OpenCV
- Scikit-learn
- Matplotlib
- Pandas
- Seaborn

Install the dependencies using:

```bash
pip install -r requirements.txt
```

The exact package versions are specified in `requirements.txt`.

---

## 10. How to Run the Project

### Google Colab

The provided notebook can be opened using Google Colab.

1. Open `COM404_CV018_Google_Colab.ipynb`.
2. Upload or connect the Intel Image Classification dataset.
3. Set the dataset directory according to the notebook configuration.
4. Run the notebook cells in order.
5. Review the generated evaluation metrics and visualization outputs.

### Local Execution

For local execution, install the required packages, prepare the dataset directories, and verify the configuration paths.

The modular implementation can be executed using the main script if its imports and dataset paths are correctly configured:

```bash
python main.py
```

---

## 11. Limitations

Although the proposed system achieves reasonable classification performance, some limitations remain:

1. The BoVW representation does not explicitly preserve the spatial arrangement of visual features.
2. Similar scene categories may contain overlapping visual patterns.
3. The classification performance depends on the selected vocabulary size.
4. Dense SIFT and K-Means can require considerable computational time for large descriptor collections.
5. The system uses a selected subset of the available dataset rather than all available training images.

---

## 12. Conclusion

This project implemented a classical image scene classification system using Dense SIFT, K-Means clustering, Bag of Visual Words, and Linear SVM.

Three visual vocabulary sizes were evaluated to study their effect on classification performance.

The experimental results show that the best accuracy of 70.33% was obtained using a vocabulary size of 500 visual words.

The project demonstrates the practical application of local feature extraction, visual representation, clustering, and supervised classification techniques in computer vision.

---

## 13. References

1. D. G. Lowe, “Distinctive Image Features from Scale-Invariant Keypoints,” *International Journal of Computer Vision*, vol. 60, pp. 91–110, 2004.

2. C. Cortes and V. Vapnik, “Support-Vector Networks,” *Machine Learning*, vol. 20, pp. 273–297, 1995.

3. G. Csurka, C. R. Dance, L. Fan, J. Willamowski, and C. Bray, “Visual Categorization with Bags of Keypoints,” *Workshop on Statistical Learning in Computer Vision, ECCV*, 2004.

4. Intel Image Classification Dataset, Kaggle.

---

## 14. Academic Integrity and Reproducibility

The reported accuracy values and evaluation results correspond to the experiments conducted for this project.

The source code, notebook, dataset information, and generated evaluation outputs are provided to support understanding and reproducibility.

The dataset itself is not redistributed within this repository; users should obtain it from its original source and follow the dataset's applicable terms of use.
