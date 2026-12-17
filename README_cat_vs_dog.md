# Cat vs Dog Image Classification Using CNN

A binary image-classification project that uses a custom Convolutional
Neural Network (CNN) built with TensorFlow/Keras to classify images as
either a cat or a dog. The notebook covers dataset acquisition, image
loading and normalization, CNN construction, model training, accuracy
visualization, and a sample prediction using OpenCV.

> **Project note:** This is an educational CNN implementation. The
> recorded training and validation results show a noticeable
> generalization gap, so the model should be treated as an experimental
> baseline rather than a production-ready classifier.

## Project Overview

The objective is to build a CNN that learns visual features from
labelled cat and dog images and predicts the class of an input image.

**Tech stack** - Python - TensorFlow / Keras - OpenCV - NumPy (through
TensorFlow image tensors) - Matplotlib - Kaggle API

## Dataset

The notebook downloads the **Cat and Dog** dataset from Kaggle:

-   Source:
    [tongpython/cat-and-dog](https://www.kaggle.com/datasets/tongpython/cat-and-dog)
-   Training directory: `training_set/training_set`
-   Test directory: `test_set/test_set`
-   Training images loaded: **8,005**
-   Test images loaded: **2,023**
-   Image format: RGB
-   Image size: **256 × 256**
-   Batch size: **64**

The dataset is loaded with `keras.utils.image_dataset_from_directory`,
with labels inferred from the class subdirectories and integer label
encoding.

### Dataset setup

The notebook uses the Kaggle command-line API. Configure your Kaggle API
credentials (`kaggle.json`) in the runtime before running the download
cells. Do not commit your Kaggle credentials to GitHub.

``` bash
kaggle datasets download -d tongpython/cat-and-dog
unzip cat-and-dog.zip -d .
```

The notebook's original paths are Colab paths under `/content/`. If
running locally, update the `directory` arguments to match your
extracted dataset location.

## Preprocessing

Images are resized to 256 × 256 by the Keras directory loader and
converted to floating-point values in the range 0--1:

``` python
def process(image, label):
    image = tensorflow.cast(image / 255.0, tensorflow.float32)
    return image, label
```

The preprocessing function is mapped over both the training and test
datasets.

## CNN Architecture

The model is implemented using the Keras `Sequential` API.

  -----------------------------------------------------------------------
  Stage                   Layer                   Configuration
  ----------------------- ----------------------- -----------------------
  Input                   Image                   256 × 256 × 3

  Convolution block 1     `Conv2D` +              32 filters, 3 × 3
                          `MaxPooling2D`          kernel, ReLU, L2
                                                  regularization

  Convolution block 2     `Conv2D` +              64 filters, 3 × 3
                          `MaxPooling2D`          kernel, ReLU, L2
                                                  regularization

  Convolution block 3     `Conv2D` +              128 filters, 3 × 3
                          `MaxPooling2D`          kernel, ReLU, L2
                                                  regularization

  Feature conversion      `Flatten`               Converts feature maps
                                                  to a vector

  Dense block 1           `Dense` + `Dropout`     128 units, ReLU

  Dense block 2           `Dense` + `Dropout`     64 units, ReLU

  Output                  `Dense`                 1 unit, sigmoid
  -----------------------------------------------------------------------

Each convolutional layer uses L2 regularization with coefficient
`0.001`. The notebook includes commented-out Batch Normalization lines;
Batch Normalization is not active in the executed architecture.

### Training configuration

  Parameter       Value
  --------------- ---------------------
  Optimizer       Adam
  Loss function   Binary Crossentropy
  Metric          Accuracy
  Epochs          10
  Batch size      64

## Training Results

The following values are taken from the recorded output of the notebook.

    Epoch   Training accuracy   Validation accuracy
  ------- ------------------- ---------------------
        1              50.59%                55.81%
        2              61.21%                67.33%
        3              69.33%                59.71%
        4              73.74%                68.12%
        5              81.80%                69.60%
        6              87.67%                69.95%
        7              92.96%                70.14%
        8              95.64%                69.75%
        9              97.19%                70.14%
       10          **98.00%**            **70.39%**

```{=html}
<details>
```
```{=html}
<summary>
```
Final recorded loss values
```{=html}
</summary>
```
-   Training loss: **0.1645**
-   Validation loss: **1.7637**

```{=html}
</details>
```
The notebook plots training accuracy and validation accuracy across
epochs using Matplotlib.

### Result interpretation

Training accuracy rises to 98.00%, while validation accuracy reaches
70.39% and largely plateaus after the early epochs. Validation loss also
increases during later epochs. This indicates **overfitting**: the model
fits the training data much more closely than it generalizes to the
validation/test data.

The notebook passes `test_ds` as `validation_data` to `model.fit`, so
this split is monitored during training. It should not be described as a
completely untouched final test set.

## Sample Prediction

The notebook demonstrates a prediction on a local image using OpenCV:

1.  Read the image using `cv2.imread`.
2.  Resize it to 256 × 256.
3.  Reshape it to a batch of one image.
4.  Pass it to `model.predict`.
5.  Interpret output `0` as `cat` and output `1` as `dog`.

The recorded sample output was `0`, which the notebook displayed as
**"its a cat"**.

**Preprocessing consistency note:** The training pipeline divides image
pixel values by 255, but the sample inference cell does not apply the
same normalization before calling `model.predict`. For consistent
inference, normalize the resized image as shown below. OpenCV also reads
images in BGR order; convert to RGB to match the training pipeline's RGB
input.

``` python
image = cv2.imread("catimage.jpeg")
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image = cv2.resize(image, (256, 256))

input_img = image.astype("float32") / 255.0
input_img = input_img.reshape((1, 256, 256, 3))

prediction = model.predict(input_img)

if prediction[0][0] < 0.5:
    print("It's a cat")
else:
    print("It's a dog")
```

This is a corrected inference example; it does not change the original
recorded notebook result.

## Repository Structure

The uploaded notebook is named `catVSdog-recognition` (without a file
extension). For easier GitHub preview and local execution, save or
rename it as `catVSdog-recognition.ipynb`.

``` text
cat-vs-dog-recognition/
├── README.md
└── catVSdog-recognition.ipynb
```

The dataset is downloaded separately by the notebook and is not required
to be committed to the repository. The sample image `catimage.jpeg` is
referenced by an absolute Colab path in the notebook; add your own
sample image or update that path before running the prediction cell
locally.

## How to Run

### 1. Clone the repository

``` bash
git clone <your-repository-url>
cd cat-vs-dog-recognition
```

### 2. Install dependencies

``` bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows
# .venv\Scripts\activate

python -m pip install --upgrade pip
pip install tensorflow opencv-python matplotlib kaggle jupyter
```

### 3. Configure Kaggle API

Place your Kaggle API token at the location expected by the Kaggle CLI
(`~/.kaggle/kaggle.json` on macOS/Linux), and set appropriate file
permissions. Keep this file private and out of version control.

### 4. Open and run the notebook

``` bash
jupyter notebook catVSdog-recognition.ipynb
```

Run the notebook cells in order. Ensure the dataset paths and
sample-image path match your local environment.

## Limitations and Future Improvements

The recorded results suggest several clear opportunities to improve the
model:

-   Add data augmentation (random flips, rotations, zoom, and shifts) to
    improve generalization.
-   Use Early Stopping and Model Checkpoint callbacks to reduce
    overfitting and retain the best validation checkpoint.
-   Tune dropout and regularization, and consider Batch Normalization.
-   Reduce model complexity or use transfer learning with a pretrained
    architecture such as MobileNetV2.
-   Keep a dedicated validation split for model selection and evaluate
    once on an independent test set.
-   Apply identical RGB conversion and normalization during training and
    inference.
-   Add precision, recall, F1-score, a confusion matrix, and sample
    prediction visualizations.

## Acknowledgements

-   Dataset: [Cat and Dog on
    Kaggle](https://www.kaggle.com/datasets/tongpython/cat-and-dog)
-   Framework: [TensorFlow](https://www.tensorflow.org/) /
    [Keras](https://keras.io/)
