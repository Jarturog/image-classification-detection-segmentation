import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from scipy.io import loadmat
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models, datasets
from PIL import Image
import os
import glob
from torchvision.models import ResNet50_Weights, VGG16_BN_Weights, Inception_V3_Weights
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
import time
# DETECTION AND SEGMENTATION
from ultralytics import YOLO
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.utils import draw_bounding_boxes, draw_segmentation_masks
import yaml
# EXPLAINABILITY
from torchcam.methods import SmoothGradCAMpp
from torchcam.utils import overlay_mask
from torchvision.transforms.functional import to_pil_image

DIMENSIONES_PREDETERMINADAS = (200, 300)
DIMENSIONES_INCEPTION = (299, 299)  # su arquitectura requiere imágenes de 299x299
DIMENSIONES_YOLO = (192, 288)  # como tiene un stride de 32, sus dimensiones deben ser múltiplos de 32
IMAGE_NET_RGB_MEAN = [0.485, 0.456, 0.406]
IMAGE_NET_RGB_STD = [0.229, 0.224, 0.225]
ROOT_DIR = os.path.join(os.getcwd(), 'data')
DATA_DIR = os.path.join(ROOT_DIR, 'caltech101', '101_ObjectCategories')
ANNOTATIONS_DIR = os.path.join(ROOT_DIR, 'caltech101', 'Annotations')
TARGET_CLASSES = ['ant', 'barrel']

datasets.Caltech101(
    root=ROOT_DIR,
    download=True
)


def parse_annotation(annotation_path, image_path):
    """
    This code is adapted from:
    https://geospatial.101workbook.org/IntroductionToImageAnalysis/Tutorial2_Classical_Machine_Learning_Boucheron.html
    """
    # Get image dimensions
    image = Image.open(image_path)
    img_width, img_height = image.size

    annotation_data = loadmat(annotation_path)

    # Get bounding box
    box_coord = annotation_data['box_coord']
    bounding_box = box_coord[:, [2, 0, 3, 1]]  # [x_min, y_min, x_max, y_max]
    bounding_box = tuple(bounding_box[0])

    # Get contour and adjust coordinates
    contour = annotation_data['obj_contour']
    contour_x = contour[0, :] + box_coord[0, 2] - 1
    contour_y = contour[1, :] + box_coord[0, 0] - 1

    # Stack x,y coordinates for OpenCV format
    contour_points = np.stack((contour_x, contour_y), axis=1)
    contour_points = contour_points.astype(np.int32)

    # Create empty mask with exact image dimensions
    mask = np.zeros((img_height, img_width), dtype=np.uint8)

    # Draw filled polygon on the mask
    cv2.fillPoly(mask, [contour_points], 1)

    # Convert mask to PIL Image
    mask_pil = Image.fromarray((mask * 255).astype(np.uint8))

    return torch.tensor(bounding_box, dtype=torch.float32), mask_pil


# Llistar les rutes de les imatges de las clases seleccionadas
filtered_data = []
class_counts = {class_name: 0 for class_name in TARGET_CLASSES}

# Crear un diccionario para mapear las clases a índices numéricos
class_to_idx = {class_name: idx for idx, class_name in enumerate(TARGET_CLASSES)}

# Recorrer los directorios de las clases seleccionadas
for class_name in TARGET_CLASSES:
    class_dir = os.path.join(DATA_DIR, class_name)

    # Obtener las rutas de todas las imágenes de esta clase
    image_paths = glob.glob(os.path.join(class_dir, '*.jpg'))

    # Añadir las imágenes al conjunto de datos
    for image_path in image_paths:
        image = Image.open(image_path).convert("RGB")  # Abrir la imagen
        image_size = image.size  # Get image dimensions

        annotation_path = image_path.replace(DATA_DIR, ANNOTATIONS_DIR).replace('image', 'annotation').replace('.jpg', '.mat')

        bounding_box, mask = parse_annotation(annotation_path, image_path)

        # Add the image, label, mask, and bounding box to filtered_data
        filtered_data.append((image, class_to_idx[class_name], bounding_box, mask))
        class_counts[class_name] += 1

# Mostrar las cantidades por clase
print(f"Cantidad de imágenes por clase: {class_counts}")


def img(c: int, i: int):
    """
    Devuelve una imagen, su clase, su bounding box y su máscara.
    :param c: Índice de la clase (0 o 1)
    :param i: Índice de la imagen (0, 1, ..., n)
    """
    class_type = TARGET_CLASSES[c]
    img_path = os.path.join(DATA_DIR, class_type, f"image_{i + 1:04d}.jpg")
    annotation_path = img_path.replace(DATA_DIR, ANNOTATIONS_DIR).replace('image', 'annotation').replace('.jpg', '.mat')
    bbox, mask = parse_annotation(annotation_path, img_path)
    return Image.open(img_path).convert("RGB"), class_type, bbox, mask


sample_images = [img(0, 0), img(0, 1), img(0, 2), img(1, 0), img(1, 1), img(1, 2)]

# Dividir las datos en train y test
train_data, test_data = train_test_split(filtered_data, test_size=0.3, random_state=42)

# Dataset personalizado


class CustomDataset(Dataset):
    def __init__(self, data, transform=None):
        self.data = data
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image, label, box, mask = self.data[idx]
        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)
            mask = (mask > 0.5).float() # After transform, ensure mask is binary
        return image, label, box, mask


# Crear los datasets para train y test
train_dataset = CustomDataset(train_data)
test_dataset = CustomDataset(test_data)

# Preparar DataLoader para el entrenamiento y la prueba
batch_size = 12
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# Comprobar la división
print(f"Cantidad de imágenes en train: {len(train_data)}")
print(f"Cantidad de imágenes en test: {len(test_data)}")

# ---------------------------------------------------- CLASSIFICATION --------------------------------------------------

LEARNING_RATE = 0.001

classifiers = []

# RESNET
# Cargar ResNet50 preentrenado
model_resnet = models.resnet50(weights=ResNet50_Weights.DEFAULT)

# Sustituir la última capa (fully connected) por una capa con 2 salidas (para "ant" y "barrel")
model_resnet.fc = nn.Linear(model_resnet.fc.in_features, 2)

classifiers.append(model_resnet)

# VGG16
# Cargar VGG16 con batch normalization preentrenado
model_vgg = models.vgg16_bn(weights=VGG16_BN_Weights.DEFAULT)

# Sustituir la última capa
model_vgg.classifier[-1] = nn.Linear(model_vgg.classifier[-1].in_features, 2)

classifiers.append(model_vgg)

# Inception
# Cargar Inception preentrenado
model_inception = models.inception_v3(weights=Inception_V3_Weights.DEFAULT)

# Sustituir la última capa
model_inception.fc = nn.Linear(model_inception.fc.in_features, 2)

classifiers.append(model_inception)


# ArMaNet (custom CNN)


class ArMaNet(nn.Module):
    def __init__(self, n_outputs=2):
        super(ArMaNet, self).__init__()

        self.n_outputs = n_outputs

        # Define the CNN layers with BatchNorm and Dropout
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=16, kernel_size=(3, 3), stride=1, padding="same"),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Dropout(0.5),

            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=(3, 3), stride=1, padding="same"),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Dropout(0.5),

            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(3, 3), stride=1, padding="same"),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Dropout(0.5),

            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=(3, 3), stride=1, padding="same"),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 2)),
            nn.Dropout(0.5),

            nn.Flatten()
        )

        # Define the fully connected layers
        self.classifier = nn.Sequential(
            nn.Linear((25 // 2) * (75 // (2 * 2)) * 128, 1024),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, n_outputs)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


model_custom = ArMaNet()
classifiers.append(model_custom)

model_custom_binary = ArMaNet(1)
classifiers.append(model_custom_binary)

print(f"Paràmetres ArMaNet: {sum(p.numel() for p in model_custom.parameters() if p.requires_grad)}")

# Prepare a DataLoader for mean and std computation
temp_transform = transforms.Compose([
    transforms.Resize(DIMENSIONES_PREDETERMINADAS),
    transforms.ToTensor(),  # Convert images to tensors without normalization
])

temp_dataset = CustomDataset(filtered_data, transform=temp_transform)
temp_loader = DataLoader(temp_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

mean = torch.zeros(3)  # Assuming RGB images (3 channels)
std = torch.zeros(3)
total_pixels = 0

# Accumulate statistics
for images, _, _, _ in temp_loader:
    # images shape: [batch_size, channels, height, width]
    batch_pixels = images.size(0) * images.size(2) * images.size(3)  # Number of pixels per batch
    total_pixels += batch_pixels
    mean += images.sum(dim=(0, 2, 3))  # Sum pixel values for each channel
    std += (images ** 2).sum(dim=(0, 2, 3))  # Sum squared pixel values for each channel

mean /= total_pixels  # Divide by total number of pixels
std = torch.sqrt(std / total_pixels - mean ** 2)  # Compute std from variance

# Print results
print(f"Calculated mean: {mean}")
print(f"Calculated std: {std}")

# Definir las transformaciones para las imágenes
armanet_transform = transforms.Compose([
    transforms.Resize(DIMENSIONES_PREDETERMINADAS),
    # transforms.RandomHorizontalFlip(),  # all the ants look to the right, but even then, accuracy is not everything
    # transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std)
])

# El resto de valores de media y desviación estándar se basan en el dataset de ImageNet
default_transform = transforms.Compose([
    transforms.Resize(DIMENSIONES_PREDETERMINADAS),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGE_NET_RGB_MEAN, std=IMAGE_NET_RGB_STD)
])

# Creamos un transform que solo redimensiona para mostrarlas sin normalizar
only_resize_transform = transforms.Compose([
    transforms.Resize(DIMENSIONES_PREDETERMINADAS)
])

resize_transform = transforms.Compose([
    transforms.Resize(DIMENSIONES_PREDETERMINADAS),
    transforms.ToTensor()
])

# Inception es especial en el sentido de que requiere que su entrada sea de 299x299
inception_transform = transforms.Compose([
    transforms.Resize(DIMENSIONES_INCEPTION),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGE_NET_RGB_MEAN, std=IMAGE_NET_RGB_STD)
])

# Mover el modelo a GPU si está disponible
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_cnn_and_plot_performance(model_name, model, transform, save_weights=False):
    is_binary = getattr(model, 'n_outputs', None) == 1

    print(f"Training {model_name}...")

    train_dataset.transform = transform
    test_dataset.transform = transform

    model.to(device)

    if isinstance(model, ArMaNet):
        epochs = 50
    else:
        epochs = 6

    # Definir la función de pérdida y el optimizador
    if is_binary:
        criterion = nn.BCEWithLogitsLoss()
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Se calcula el accuracy porque, aunque F1-score sea más equilibrado, accuracy es más fácil de interpretar y calcular
    # Además, las clases están prácticamente balanceadas, por lo que no hay problemas con el accuracy
    train_losses = []
    train_accuracies = []

    test_losses = []
    test_accuracies = []
    # Entrenamiento del modelo
    for epoch in range(epochs):

        epoch_train_loss = 0
        epoch_train_accuracy = 0
        i_batch = None
        # Iteram els batches.
        for i_batch, (inputs, labels, _, _) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)
            model.train()
            # Zero gradients
            optimizer.zero_grad()
            if is_binary:
                labels = torch.unsqueeze(labels, 1).float()

            # Forward pass
            if isinstance(model, models.Inception3):  # Check if the model is Inception v3
                labels_predicted, aux_labels_predicted = model(inputs)
                loss = criterion(labels_predicted, labels) + 0.4 * criterion(aux_labels_predicted,
                                                                             labels)  # Combine losses
            # source: https://web.archive.org/web/20230521031557/https://pytorch.org/tutorials/beginner/finetuning_torchvision_models_tutorial.html#model-training-and-validation-code
            else:
                labels_predicted = model(inputs)
                loss = criterion(labels_predicted, labels)

            # Backward pass
            model.zero_grad()
            loss.backward()
            with torch.no_grad():
                optimizer.step()

            model.eval()
            labels_predicted = model(inputs)
            epoch_train_loss += criterion(labels_predicted, labels).detach()

            if is_binary:
                labels_predicted_classes = labels_predicted.detach().cpu().numpy() > 0.5
            else:
                labels_predicted_classes = torch.argmax(labels_predicted, dim=1).cpu()
            epoch_train_accuracy += accuracy_score(labels.cpu(), labels_predicted_classes)

        train_losses.append(epoch_train_loss / (i_batch + 1))
        train_accuracies.append(100 * epoch_train_accuracy / (i_batch + 1))

        print(f"Epoch {epoch + 1} - {model_name} Loss: {train_losses[-1]} - Train Accuracy: {train_accuracies[-1]}%")

        epoch_test_loss = 0
        epoch_test_accuracy = 0

        with torch.no_grad():
            for i_batch, (inputs, labels, _, _) in enumerate(test_loader):
                inputs, labels = inputs.to(device), labels.to(device)
                labels_predicted = model(inputs)
                if is_binary:
                    labels = torch.unsqueeze(labels, 1).float()
                epoch_test_loss += criterion(labels_predicted, labels).detach()

                if is_binary:
                    labels_predicted_classes = labels_predicted.detach().cpu().numpy() > 0.5
                else:
                    labels_predicted_classes = torch.argmax(labels_predicted, 1).cpu()
                epoch_test_accuracy += accuracy_score(labels, labels_predicted_classes)

        test_losses.append(epoch_test_loss / (i_batch + 1))
        test_accuracies.append(100 * epoch_test_accuracy / (i_batch + 1))

        print(f"Epoch {epoch + 1} - {model_name} Test Loss: {test_losses[-1]} - Test Accuracy: {test_accuracies[-1]}%")

    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Train Loss")
    plt.plot(test_losses, label="Test Loss")
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.title(f'{model_name} - Train vs Test Loss')

    plt.subplot(1, 2, 2)
    plt.plot(train_accuracies, label="Train Accuracy")
    plt.plot(test_accuracies, label="Test Accuracy")
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.title(f'{model_name} - Train vs Test Accuracy')

    plt.tight_layout()
    plt.show()

    if save_weights:
        torch.save(model.state_dict(), f"{model_name}_weights.pth")


def plot_confusion_matrices_and_print_metrics(model_name, model, transform):
    is_binary = getattr(model, 'n_outputs', None) == 1
    _, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    model.to(device)
    model.eval()

    for idx, whole_dataset in enumerate([False, True]):

        images_and_classes = [(img, label) for img, label, _, _ in test_data]
        if whole_dataset:
            images_and_classes.extend([(img, label) for img, label, _, _ in train_data])

        input = torch.cat([transform(img)[None, :, :, :] for img, _ in images_and_classes]).to(device)
        classes = [target_class for _, target_class in images_and_classes]

        start_time = time.time()

        with torch.no_grad():
            output = model(input)

        end_time = time.time()
        average_inference_time = (end_time - start_time) / len(input)

        if is_binary:
            predictions = output.data.detach() > 0.5
        else:
            predictions = torch.argmax(output.data, 1).detach()
        predictions = predictions.cpu().numpy()

        # Calculate metrics
        accuracy = accuracy_score(classes, predictions)
        precision = precision_score(classes, predictions)
        recall = recall_score(classes, predictions)
        f1 = f1_score(classes, predictions)

        metrics = {
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "Avg Inference Time per Sample (s)": average_inference_time
        }

        metrics_str = "Métricas de " + model_name + (" (Train + Test Set)" if whole_dataset else " (Test Set)") + "\n"
        for metric, value in metrics.items():
            metrics_str += f"{metric}: {value:.4f}\n"
        print(metrics_str)

        cm = confusion_matrix(classes, predictions)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=TARGET_CLASSES)

        ax = ax1 if idx == 0 else ax2
        disp.plot(ax=ax, cmap='Blues')
        ax.set_title("Matriz de confusión" + (" (Train + Test Set)" if whole_dataset else " (Test Set)"))

    plt.suptitle(f"Matrices de Confusión de {model_name}")
    plt.show()


# Entrenar y evaluar los modelos
for model in classifiers:
    if isinstance(model, models.Inception3):
        transform = inception_transform
    elif isinstance(model, ArMaNet):
        transform = armanet_transform
    else:
        transform = default_transform

    is_binary = getattr(model, 'n_outputs', None) == 1
    model_name = ("Binary" if is_binary else "") + model.__class__.__name__
    if not os.path.exists(f"{model_name}_weights.pth"):
        train_cnn_and_plot_performance(model_name, model, transform, True)
    else:
        model.load_state_dict(torch.load(f"{model_name}_weights.pth", weights_only=False))

    plot_confusion_matrices_and_print_metrics(model_name, model, transform)

# ---------------------------------------------------- DETECTION AND SEGMENTATION --------------------------------------

yolo_transform = transforms.Compose([
    transforms.Resize(DIMENSIONES_YOLO),
    transforms.ToTensor()
])


def prepare_yolo_dataset():
    # Define YOLO dataset directory
    yolo_dir = os.path.join(os.getcwd(), 'yolo_dataset')
    if os.path.exists(yolo_dir):
        raise FileExistsError(f"Directory {yolo_dir} already exists. Please remove it and try again.")

    # Create directories
    for split in ['train', 'val']:
        os.makedirs(os.path.join(yolo_dir, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(yolo_dir, split, 'labels'), exist_ok=True)

    # Create YAML configuration
    yaml_content = {
        'path': os.path.abspath(yolo_dir),
        'train': os.path.join('train', 'images'),
        'val': os.path.join('val', 'images'),
        'names': {i: name for i, name in enumerate(TARGET_CLASSES)}
    }

    # Convert data to YOLO format
    for i, (image, label, box, _) in enumerate(train_data):
        # Save image
        image_path = os.path.join(yolo_dir, 'train', 'images', f'image_{i}.jpg')
        image.save(image_path)

        # The box comes in format [x_min, y_min, x_max, y_max]
        # Convert to YOLO format (normalized xcenter, ycenter, width, height)
        img_w, img_h = image.size
        x_min, y_min, x_max, y_max = box

        # Normalize to 0-1 range and convert to YOLO format
        x_center = ((x_min + x_max) / 2) / img_w
        y_center = ((y_min + y_max) / 2) / img_h
        width = (x_max - x_min) / img_w
        height = (y_max - y_min) / img_h

        # Save label
        label_path = os.path.join(yolo_dir, 'train', 'labels', f'image_{i}.txt')
        with open(label_path, 'w') as f:
            f.write(f'{label} {x_center} {y_center} {width} {height}\n')

    # Do the same for validation data
    for i, (image, label, box, _) in enumerate(test_data):
        image_path = os.path.join(yolo_dir, 'val', 'images', f'image_{i}.jpg')
        image.save(image_path)

        # Convert box coordinates
        img_w, img_h = image.size
        x_min, y_min, x_max, y_max = box

        x_center = ((x_min + x_max) / 2) / img_w
        y_center = ((y_min + y_max) / 2) / img_h
        width = (x_max - x_min) / img_w
        height = (y_max - y_min) / img_h

        # Ensure values are within 0-1 range
        x_center = max(0, min(1, x_center))
        y_center = max(0, min(1, y_center))
        width = max(0, min(1, width))
        height = max(0, min(1, height))

        label_path = os.path.join(yolo_dir, 'val', 'labels', f'image_{i}.txt')
        with open(label_path, 'w') as f:
            f.write(f'{label} {x_center} {y_center} {width} {height}\n')

    # Save YAML file
    yaml_path = os.path.join(yolo_dir, 'data.yaml')
    with open(yaml_path, 'w') as f:
        yaml.dump(yaml_content, f)

    return yaml_path


def train_yolo(yolo_model_str):
    train_dataset.transform = yolo_transform
    test_dataset.transform = yolo_transform

    # Prepare dataset in YOLO format
    yaml_path = prepare_yolo_dataset()

    # Initialize model
    model = YOLO(yolo_model_str)

    # Train the model
    model.train(
        data=yaml_path,
        epochs=20,
        imgsz=DIMENSIONES_YOLO,
        batch=batch_size,
        save=True
    )

    return model


def prepare_mask_rcnn_dataset(data):
    """
    Prepare dataset for Mask R-CNN training by converting annotations to the required format.
    Returns a list of tuples (image_tensor, target_dict).
    Based on:
    https://pytorch.org/tutorials/intermediate/torchvision_tutorial.html
    """
    processed_data = []

    for image, label, bbox, mask in data:
        # Convert image to tensor and ensure it's in the correct format
        image_tensor = resize_transform(image)
        mask_tensor = resize_transform(mask)

        # Convert box coordinates to tensor and correct format [x1, y1, x2, y2]
        boxes = bbox.unsqueeze(0)  # Add batch dimension

        # Ensure boxes are within image bounds
        boxes = torch.clamp(boxes, min=0)
        boxes[..., [0, 2]] = torch.clamp(boxes[..., [0, 2]], max=image.size[0])
        boxes[..., [1, 3]] = torch.clamp(boxes[..., [1, 3]], max=image.size[1])

        # Create target dictionary
        target = {
            'boxes': boxes,
            'labels': torch.tensor([label + 1], dtype=torch.int64),  # Add 1 because 0 is background
            'masks': mask_tensor.unsqueeze(0),  # [1, H, W]
            'image_id': torch.tensor([len(processed_data)]),
            'area': (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]),
            'iscrowd': torch.zeros((1,), dtype=torch.int64)
        }

        processed_data.append((image_tensor, target))

    return processed_data


def get_mask_rcnn_model(num_classes, weights):
    """
    Get a pre-trained Mask R-CNN model and modify it for fine-tuning.
    Based on:
    https://pytorch.org/tutorials/intermediate/torchvision_tutorial.html
    """
    model = models.detection.maskrcnn_resnet50_fpn(weights=weights)
    # Replace the pre-trained box predictor with a new one
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    # Replace the pre-trained mask predictor with a new one
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    model.roi_heads.mask_predictor = MaskRCNNPredictor(
        in_features_mask,
        hidden_layer,
        num_classes
    )

    return model


def train_mask_rcnn(model, train_data, test_data, num_epochs):
    """
    Train the Mask R-CNN model.
    """
    # Prepare datasets
    train_dataset = prepare_mask_rcnn_dataset(train_data)
    test_dataset = prepare_mask_rcnn_dataset(test_data)

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda x: tuple(zip(*x))  # Custom collate function for detection
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda x: tuple(zip(*x))
    )

    # Move model to device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    # Initialize optimizer
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=LEARNING_RATE, momentum=0.9)

    # Learning rate scheduler
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

    # Training loop
    train_losses = []
    test_losses = []

    for epoch in range(num_epochs):

        model.train()
        epoch_loss = 0

        # Training phase
        for images, targets in train_loader:
            # Move data to device
            images = [image.to(device) for image in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            # Forward pass
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            # Backward pass
            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            # Update progress bar
            epoch_loss += losses.item()

        # Update learning rate
        lr_scheduler.step()

        # Calculate average loss for the epoch
        avg_train_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # Validation phase
        model.train() # Con eval() no devuelve el loss
        val_loss = 0
        with torch.no_grad():
            for images, targets in test_loader:
                images = [image.to(device) for image in images]
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

                loss_dict = model(images, targets)
                losses = sum(loss for loss in loss_dict.values())

                val_loss += losses.item()
        model.eval()
        avg_val_loss = val_loss / len(test_loader)
        test_losses.append(avg_val_loss)

        print(f'Epoch {epoch + 1} - Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}')

    # Plot training results
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(test_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Mask R-CNN Training Progress')
    plt.legend()
    plt.show()

    return model

# YOLO
# Cargar el modelo preentrenado YOLOv8 para detección de objetos
yolo_model_str = "yolov8m.pt"
yolo_model = YOLO(yolo_model_str)
weights_path = 'yolo_weights.pt'
if os.path.exists(weights_path):
    print(f"Loading existing weights from {weights_path}")
    fine_tuned_yolo_model = YOLO(weights_path)
else:
    fine_tuned_yolo_model = train_yolo(yolo_model_str)

# Mask R-CNN
mask_rcnn_model = models.detection.maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT)

# Initialize and train the model
num_classes = len(TARGET_CLASSES) + 1  # Add 1 for background class
fine_tuned_mask_rcnn_model = get_mask_rcnn_model(num_classes, weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT)

if not os.path.exists(f"mask_rcnn_weights.pth"):
    fine_tuned_mask_rcnn_model = train_mask_rcnn(fine_tuned_mask_rcnn_model, train_data, test_data, 20)
    # Save the trained model
    torch.save(fine_tuned_mask_rcnn_model.state_dict(), 'mask_rcnn_weights.pth')
else:
    fine_tuned_mask_rcnn_model.load_state_dict(torch.load(f"mask_rcnn_weights.pth", weights_only=False))
fine_tuned_mask_rcnn_model.eval()

yolo_model.eval()
fine_tuned_yolo_model.eval()
mask_rcnn_model.eval()

for sample_image, _, _, _ in sample_images:
    image_tensor = yolo_transform(sample_image)[None, :, :, :]

    # YOLO
    result = yolo_model(image_tensor)[0]
    conf_yolo = result.boxes.conf[0] if len(result.boxes) > 0 else 0
    if len(result.boxes) > 0:
        best_box_idx = result.boxes.conf.argmax()
        result.boxes = result.boxes[best_box_idx:best_box_idx + 1]
    detection_yolo_img = torch.from_numpy(result.plot()).permute(2, 0, 1).permute(1, 2, 0)  # Convertir BGR a RGB

    # Fine-tuned YOLO
    result = fine_tuned_yolo_model(image_tensor)[0]
    conf_fine_tuned_yolo = result.boxes.conf[0] if len(result.boxes) > 0 else 0
    if len(result.boxes) > 0:
        best_box_idx = result.boxes.conf.argmax()
        result.boxes = result.boxes[best_box_idx:best_box_idx + 1]
    best_detection_fine_tuned_yolo_img = torch.from_numpy(result.plot()).permute(2, 0, 1).permute(1, 2, 0)

    # Mask R-CNN
    with torch.no_grad():
        result = mask_rcnn_model(image_tensor)[0]

    if len(result['scores']) > 0:
        best_score_idx = result['scores'].argmax()
        best_box = result['boxes'][best_score_idx:best_score_idx + 1]
        best_mask = result['masks'][best_score_idx:best_score_idx + 1]
        best_label = result['labels'][best_score_idx:best_score_idx + 1]
        score_mask_rcnn = result['scores'][best_score_idx:best_score_idx + 1].item()
        pred_label = MaskRCNN_ResNet50_FPN_Weights.DEFAULT.meta["categories"][best_label]
        # previous line code obtained from https://pytorch.org/vision/main/auto_examples/others/plot_visualization_utils.html
        drawn_box = draw_bounding_boxes(image_tensor[0], best_box, [f"{pred_label}: {score_mask_rcnn:.3f}"], "red")
        drawn_mask = draw_segmentation_masks(image_tensor[0], masks=best_mask[0, 0, :, :] > 0.5, alpha=0.8, colors="blue")
    else:
        drawn_box = image_tensor[0]
        drawn_mask = image_tensor[0]
        score_mask_rcnn = 0

    # Mask R-CNN
    with torch.no_grad():
        result = fine_tuned_mask_rcnn_model(image_tensor)[0]

    if len(result['scores']) > 0:
        best_score_idx = result['scores'].argmax()
        best_box = result['boxes'][best_score_idx:best_score_idx + 1]
        best_mask = result['masks'][best_score_idx:best_score_idx + 1]
        best_label = result['labels'][best_score_idx:best_score_idx + 1]
        score_fine_tuned_mask_rcnn = result['scores'][best_score_idx:best_score_idx + 1].item()
        pred_label = MaskRCNN_ResNet50_FPN_Weights.DEFAULT.meta["categories"][best_label]
        # previous line code obtained from https://pytorch.org/vision/main/auto_examples/others/plot_visualization_utils.html
        fine_tuned_drawn_box = draw_bounding_boxes(image_tensor[0], best_box, [f"{pred_label}: {score_fine_tuned_mask_rcnn:.3f}"],
                                        "red")
        fine_tuned_drawn_mask = draw_segmentation_masks(image_tensor[0], masks=best_mask[0, 0, :, :] > 0.5, alpha=0.8,
                                             colors="blue")
    else:
        fine_tuned_drawn_box = image_tensor[0]
        fine_tuned_drawn_mask = image_tensor[0]
        score_fine_tuned_mask_rcnn = 0

    _, axs = plt.subplots(2, 2, figsize=(12, 12))

    axs[0, 0].imshow(detection_yolo_img)
    axs[0, 0].set_title(f"YOLO's Best Bounding Box with a confidence of {conf_yolo:.3f}")
    axs[0, 0].axis("off")

    axs[0, 1].imshow(best_detection_fine_tuned_yolo_img)
    axs[0, 1].set_title(f"Fine-tuned YOLO's Best Bounding Box with a confidence of {conf_fine_tuned_yolo:.3f}")
    axs[0, 1].axis("off")

    axs[1, 0].imshow(drawn_box.permute(1, 2, 0))
    axs[1, 0].set_title(f"Mask R-CNN's Best Bounding Box with a score of {score_mask_rcnn:.3f}")
    axs[1, 0].axis("off")

    axs[1, 1].imshow(fine_tuned_drawn_box.permute(1, 2, 0))
    axs[1, 1].set_title(f"Fine-tuned Mask R-CNN's Best Bounding Box with a score of {score_fine_tuned_mask_rcnn:.3f}")
    axs[1, 1].axis("off")

    plt.suptitle("Detección de Objetos con YOLO y Mask R-CNN")
    plt.tight_layout()
    plt.show()

    _, axs = plt.subplots(1, 2, figsize=(12, 6))

    axs[0].imshow(drawn_mask.permute(1, 2, 0))
    axs[0].set_title(f"Mask R-CNN's Best Segmentation Mask with a score of {score_mask_rcnn:.3f}")
    axs[0].axis("off")

    axs[1].imshow(fine_tuned_drawn_mask.permute(1, 2, 0))
    axs[1].set_title(f"Fine-tuned Mask R-CNN's Best Segmentation Mask with a score of {score_fine_tuned_mask_rcnn:.3f}")
    axs[1].axis("off")

    plt.suptitle("Segmentación de objetos con con Mask R-CNN")
    plt.tight_layout()
    plt.show()

# ---------------------------------------------------- EXPLAINABILITY --------------------------------------------------

armanet_convolutional_layer = None
for conv_layer in model_custom.features:
    if isinstance(conv_layer, nn.Conv2d):
        armanet_convolutional_layer = conv_layer
model_custom.eval()

model_resnet.eval()
resnet_convolutional_layer = model_resnet.layer4

armanet_cam_extractor = SmoothGradCAMpp(model_custom, armanet_convolutional_layer)
resnet_cam_extractor = SmoothGradCAMpp(model_resnet, resnet_convolutional_layer)

for sample_image, _, _, _ in sample_images:
    input_tensor = default_transform(sample_image)
    # Preprocess your data and feed it to the model
    out_armanet = model_custom(input_tensor.unsqueeze(0))
    out_resnet = model_resnet(input_tensor.unsqueeze(0))
    # Retrieve the CAM by passing the class index and the model output
    cam_armanet = armanet_cam_extractor(out_armanet.squeeze(0).argmax().item(), out_armanet)[0]
    cam_resnet = resnet_cam_extractor(out_resnet.squeeze(0).argmax().item(), out_resnet)[0]

    pil_image = to_pil_image(input_tensor)

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # Show original image
    axes[0, 0].imshow(only_resize_transform(sample_image))
    axes[0, 0].axis('off')
    axes[0, 0].set_title('Resized Image')

    # Show CAM visualization
    axes[0, 1].imshow(cam_resnet.squeeze(0).numpy())
    axes[0, 1].axis('off')
    axes[0, 1].set_title('CAM Visualization ResNet')

    # Show CAM overlay
    result = overlay_mask(pil_image, to_pil_image(cam_resnet.squeeze(0), mode='F'), alpha=0.5)
    axes[0, 2].imshow(result)
    axes[0, 2].axis('off')
    axes[0, 2].set_title('CAM Overlay ResNet')

    # Show original image
    axes[1, 0].imshow(only_resize_transform(sample_image))
    axes[1, 0].axis('off')
    axes[1, 0].set_title('Resized Image')

    # Show CAM visualization
    axes[1, 1].imshow(cam_armanet.squeeze(0).numpy())
    axes[1, 1].axis('off')
    axes[1, 1].set_title('CAM Visualization ArMaNet')

    # Show CAM overlay
    result = overlay_mask(pil_image, to_pil_image(cam_armanet.squeeze(0), mode='F'), alpha=0.5)
    axes[1, 2].imshow(result)
    axes[1, 2].axis('off')
    axes[1, 2].set_title('CAM Overlay ArMaNet')

    plt.suptitle(f"SmoothGradCAM++ for a sample image using {model_resnet.__class__.__name__} and {model_custom.__class__.__name__}")
    plt.tight_layout()
    plt.show()

armanet_cam_extractor.remove_hooks()
resnet_cam_extractor.remove_hooks()
