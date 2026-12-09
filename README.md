# -Building-an-AI-Classifier-Identifying-Cats-Dogs-Pandas-with-PyTorch
Developed a PyTorch-based AI model to classify images of cats, dogs, and pandas using deep learning and neural networks.

## Project Overview
To classify images of cats, dogs, and pandas using Transfer Learning and PyTorch with a pre-trained ResNet18 model.

## Dataset
Dataset Name: cats, dogs and pandas dataset
## Kaggle Usage: 
Download the Cats, Dogs and Pandas dataset from Kaggle using the dataset link and Kaggle API.
#### Kaggle Link:
https://www.kaggle.com/datasets/sohampatel26/animal-detection-dataset-cats-dogs-and-pandas

## Step-by-Step Procedure

1. **Import Libraries:** Import PyTorch, Torchvision, NumPy, Matplotlib, Scikit-learn, and other required libraries.

2. **Check GPU:** Verify CUDA availability and select GPU or CPU for model training.

3. **Load Dataset:** Load the downloaded Kaggle dataset and organize images into training and testing folders.

4. **Preprocess Images:** Resize images to 224×224, normalize them, and apply data augmentation.

5. **Load Pre-trained Model:** Load ResNet18 and freeze its convolutional layers.

6. **Modify and Train Model:** Add a classifier with 256 neurons and 3 output neurons. Train using Adam optimizer and CrossEntropyLoss for 10–15 epochs.

7. **Evaluate and Predict:** Calculate test loss and accuracy, display the confusion matrix, and predict new images as Cats, Dogs, or Pandas.

## Program 
```
import os
import zipfile
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from google.colab import files
from PIL import Image
# CUDA Check: Verify whether GPU is available for faster model training.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("PyTorch Version:", torch.__version__)
print("CUDA Available:", torch.cuda.is_available())
print("Device:", device)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

uploaded = files.upload()
zip_path = next(iter(uploaded))
extract_path = "/content/data"
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_path)

train_path = "/content/data/autoyos-data/train"
test_path = "/content/data/autoyos-data/test"
print("Training folders:", os.listdir(train_path))
print("Testing folders:", os.listdir(test_path))

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
 )
])

train_data = datasets.ImageFolder(
    train_path,
    transform=train_transform
)
val_data = datasets.ImageFolder(
    train_path,
    transform=test_transform
)
test_data = datasets.ImageFolder(
    test_path,
    transform=test_transform
)
print("Classes:", train_data.classes)
print("Training images:", len(train_data))
print("Testing images:", len(test_data))
assert train_data.classes == test_data.classes
train_size = int(0.8 * len(train_data))
val_size = len(train_data) - train_size
train_subset, _ = random_split(
    train_data,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)
_, val_subset = random_split(
    val_data,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)
print("Training samples:", len(train_subset))
print("Validation samples:", len(val_subset))

train_loader = DataLoader(
    train_subset,
    batch_size=32,
    shuffle=True,
    num_workers=2
)
val_loader = DataLoader(
    val_subset,
    batch_size=32,
    shuffle=False,
    num_workers=2
)
test_loader = DataLoader(
    test_data,
    batch_size=32,
    shuffle=False,
    num_workers=2
)
print("DataLoaders created successfully!")

model = models.resnet18(
    weights=models.ResNet18_Weights.DEFAULT
)
# Freeze pretrained layers
for param in model.parameters():
    param.requires_grad = False
# Replace final classification layer
model.fc = nn.Sequential(
    nn.Linear(model.fc.in_features, 256),
    nn.ReLU(),
    nn.Dropout(0.5),
    nn.Linear(256, 3)
)
model = model.to(device)
print("ResNet18 model created successfully!")
print("Classes:", train_data.classes)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(
    model.fc.parameters(),
    lr=0.001
)
epochs = 10

best_accuracy = 0
train_accuracies = []
val_accuracies = []
for epoch in range(epochs):
    # Training
    model.train()
    correct = 0
    total = 0
    train_loss = 0
    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    train_acc = 100 * correct / total
    train_loss = train_loss / total
    # Validation
    model.eval()
    correct = 0
    total = 0
    val_loss = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    val_acc = 100 * correct / total
    val_loss = val_loss / total
    train_accuracies.append(train_acc)
    val_accuracies.append(val_acc)
    # Save best model
    if val_acc > best_accuracy:
        best_accuracy = val_acc
        torch.save(model.state_dict(), "best_model.pth")
    print(
        f"Epoch [{epoch+1}/{epochs}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Accuracy: {train_acc:.2f}% "
        f"Val Loss: {val_loss:.4f} "
        f"Val Accuracy: {val_acc:.2f}%"
    )
print("Training completed!")
print("Best Validation Accuracy:", best_accuracy)

plt.plot(train_accuracies, label="Training Accuracy")
plt.plot(val_accuracies, label="Validation Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy (%)")
plt.title("Training and Validation Accuracy")
plt.legend()
plt.show()

model.load_state_dict(
    torch.load("best_model.pth", map_location=device)
)
model.eval()
correct = 0
total = 0
test_loss = 0
all_predictions = []
all_labels = []
with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        test_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        all_predictions.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
test_loss = test_loss / total
test_accuracy = 100 * correct / total
print("Test Loss:", round(test_loss, 4))
print("Test Accuracy:", round(test_accuracy, 2), "%")

cm = confusion_matrix(
    all_labels,
    all_predictions
)
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=train_data.classes
)
disp.plot(cmap="Blues")
plt.title("Cat Dog Panda Confusion Matrix")
plt.show()

print("Classes:", train_data.classes)
print("Cat images:", len(os.listdir(train_path + "/cat")))
print("Dog images:", len(os.listdir(train_path + "/dog")))
print("Panda images:", len(os.listdir(train_path + "/panda")))

model.eval()
class_names = train_data.classes
# Store images from all three classes
class_images = {
    'cat': [],
    'dog': [],
    'panda': []
}
# Collect 4 images from each animal
for i in range(len(test_data)):
    image, label = test_data[i]
    animal = class_names[label]
    if len(class_images[animal]) < 4:
        class_images[animal].append((image, label))
    if all(len(class_images[c]) == 4 for c in class_names):
        break
# Display predictions
plt.figure(figsize=(12, 10))
count = 0
for animal in class_names:
    for image, label in class_images[animal]:
        image_input = image.unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(image_input)
            probabilities = torch.softmax(output, dim=1)
            predicted = torch.argmax(probabilities, dim=1).item()
        img = image.permute(1, 2, 0).numpy()
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = np.clip(img * std + mean, 0, 1)
        plt.subplot(3, 4, count + 1)
        plt.imshow(img)
        actual = class_names[label]
        prediction = class_names[predicted]
        plt.title(
            f"Actual: {actual}\nPredicted: {prediction}",
            color="green" if actual == prediction else "red"
        )
        plt.axis("off")
        count += 1
plt.suptitle("Cat, Dog and Panda Image Classification", fontsize=16)
plt.tight_layout()
plt.show()
```
## Outputs

<img width="345" height="245" alt="image" src="https://github.com/user-attachments/assets/cda451a8-077f-4d6f-b5fc-9da32a9c2743" />

<img width="405" height="257" alt="image" src="https://github.com/user-attachments/assets/6edeeafb-37d1-475a-943a-a740f1b70086" />

<img width="696" height="543" alt="image" src="https://github.com/user-attachments/assets/fb8e48c7-e52d-4340-bf8f-9b5a6f0f1005" />

## Result
Successfully developed an AI image classifier using PyTorch and Transfer Learning to identify cats, dogs, and pandas.
