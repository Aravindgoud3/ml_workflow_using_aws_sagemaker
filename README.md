# Heart Disease Prediction Using AWS SageMaker
### Overview

This project demonstrates how to build, train, deploy, and evaluate a machine learning model entirely on AWS SageMaker to predict heart disease in patients. Using SageMaker’s built-in XGBoost algorithm, I created an end-to-end cloud-native ML workflow that handles data storage, model training, inference, and cleanup in a seamless manner.

The project highlights how SageMaker simplifies MLOps by taking care of infrastructure provisioning, distributed training, automatic scaling, and endpoint deployment.

## Dataset

The dataset contains clinical and demographic features for predicting heart disease:

- Age: Patient age

- RestingBP: Resting blood pressure

- Cholesterol: Cholesterol levels

- FastingBS: Fasting blood sugar (0 or 1)

- MaxHR: Maximum heart rate achieved

- Oldpeak: ST depression induced by exercise

- Sex_M: Male indicator (1 = Male, 0 = Female)

- ChestPainType_ATA/NAP/TA: Chest pain type

- RestingECG_Normal/ST: Resting ECG readings

- ExerciseAngina_Y: Exercise-induced angina

- ST_Slope_Flat/Up: Slope of peak exercise ST segment

- HeartDisease: Target variable (0 = No, 1 = Yes)

The dataset is preprocessed so that all features are numeric, and the target column is placed first for SageMaker XGBoost requirements.

## SageMaker Workflow
### Set Up SageMaker Environment

Created a SageMaker Notebook instance with a valid IAM role that has SageMaker and S3 permissions.

Configured a unique S3 bucket to store training and testing datasets, model artifacts, and output.

SageMaker handles all underlying compute resources, so I did not need to manage servers or clusters manually.

### Data Preparation in SageMaker

Split the dataset into training (70%) and testing (30%) sets using pandas and NumPy.

Converted datasets to CSV format without headers and index to comply with built-in XGBoost requirements.

Uploaded the train/test CSV files directly to S3 using boto3.

This allows SageMaker training jobs to directly pull data from S3 without local dependency issues.

### XGBoost Model Setup

Used SageMaker’s built-in XGBoost container (repo_version='1.7-1').

Defined hyperparameters such as max_depth, eta, gamma, subsample, objective, and num_round.

Created a SageMaker Estimator using modern SDK v2 syntax (image_uri, TrainingInput).

Configured training to use spot instances to reduce cost and set training/validation datasets from S3.

SageMaker automatically provisions the training instance, runs the algorithm, monitors logs, and saves the trained model to S3.

### Train the Model

Initiated training via estimator.fit(), which handled:

Provisioning the instance

Loading the data from S3

Running the XGBoost training algorithm

Saving the trained model artifacts to S3

SageMaker provides automatic monitoring of training metrics and logs in real-time.

### Deploy the Model as Real-Time Endpoint

Deployed the trained model to a real-time inference endpoint with a single instance.

SageMaker handled server provisioning, scaling, and network configuration automatically.

This allows sending data to the endpoint and receiving predictions immediately, without managing servers.

### Make Predictions in SageMaker

Used CSVSerializer to send feature arrays to the endpoint.

Parsed predictions returned as text into NumPy arrays.

Rounded predictions to binary labels (0 or 1).

SageMaker simplifies inference by managing data serialization and endpoint communication seamlessly.

### Model Evaluation

Calculated confusion matrix, classification report, accuracy, precision, recall, F1-score using sklearn.

Visualized confusion matrix with ConfusionMatrixDisplay.

This demonstrates how SageMaker integrates easily with standard Python ML libraries for analysis.

### Cleanup

Deleted the SageMaker endpoint to avoid ongoing costs.

Removed all S3 objects used for training, testing, and model artifacts.

SageMaker makes resource management easy, preventing unnecessary charges.

## Key Features

- End-to-end SageMaker workflow: data in S3 → training → endpoint deployment → evaluation → cleanup.

- Built-in XGBoost: fast, scalable, optimized container with minimal setup.

- Spot instance training: cost-efficient training with minimal manual intervention.

- Real-time inference endpoint: easy to get predictions on new patient data.

- Integration with Python ML libraries: seamless evaluation using sklearn and visualization with matplotlib.

- Cloud-native MLOps workflow: no manual server management, fully reproducible.

## Requirements

- AWS Account with SageMaker, S3, and IAM permissions

- SageMaker Notebook or Studio

- Python 3.x

- Libraries: boto3, sagemaker, pandas, numpy, sklearn, matplotlib

## How to Run

- Launch a SageMaker Notebook instance.

- Upload heart_disease.csv to the notebook.

- Run the notebook step by step:

    - Data upload to S3

    - XGBoost training

    - Endpoint deployment

    - Predictions and evaluation

- After finishing, delete the endpoint and S3 objects to save costs.

## Outcome

- Successfully trained a heart disease prediction model using SageMaker.

- Demonstrated cloud-native ML workflow with minimal local dependencies.

- Easily reproducible and scalable for larger datasets or different ML algorithms.