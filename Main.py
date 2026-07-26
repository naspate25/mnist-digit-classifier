# Import PyTorch.
import torch

# Import neural-network tools from PyTorch.
from torch import nn

# Import the DataLoader.
# DataLoader divides the dataset into smaller batches.
from torch.utils.data import DataLoader

# Import datasets from torchvision.
from torchvision import datasets

# Import transforms.
# Transforms convert the MNIST images into tensors.
from torchvision import transforms

# Import matplotlib so we can display an image.
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. LOAD THE TRAINING DATA
# --------------------------------------------------

training_data = datasets.MNIST(
    root="data",
    train=True,
    download=True,
    transform=transforms.ToTensor()
)


# --------------------------------------------------
# 2. LOAD THE TEST DATA
# --------------------------------------------------

test_data = datasets.MNIST(
    root="data",
    train=False,
    download=True,
    transform=transforms.ToTensor()
)


print("Training images:", len(training_data))
print("Testing images:", len(test_data))


# --------------------------------------------------
# 3. DISPLAY ONE TRAINING EXAMPLE
# --------------------------------------------------

image, label = training_data[0]

print("Label:", label)
print("Image shape:", image.shape)

display_image = image.squeeze()

plt.imshow(display_image, cmap="gray")
plt.title(f"Correct Label: {label}")
plt.axis("off")
plt.show()


# --------------------------------------------------
# 4. CREATE DATALOADERS
# --------------------------------------------------

# The number of images processed at one time.
batch_size = 64

# Divide the training dataset into batches.
train_loader = DataLoader(
    training_data,
    batch_size=batch_size,
    shuffle=True
)

# Divide the testing dataset into batches.
test_loader = DataLoader(
    test_data,
    batch_size=batch_size,
    shuffle=False
)

print("Training batches:", len(train_loader))
print("Testing batches:", len(test_loader))


# --------------------------------------------------
# 5. CREATE THE NEURAL NETWORK
# --------------------------------------------------

class NeuralNetwork(nn.Module):

    def __init__(self):
        # Initialize the parent nn.Module class.
        super().__init__()

        # Flatten changes each 28 x 28 image into a list of 784 pixels.
        self.flatten = nn.Flatten()

        # Create the layers of the neural network.
        self.network = nn.Sequential(

            # Input layer:
            # 784 pixel values go into 128 neurons.
            nn.Linear(28 * 28, 128),

            # ReLU introduces nonlinearity.
            nn.ReLU(),

            # Hidden layer:
            # 128 values go into 64 neurons.
            nn.Linear(128, 64),

            # Another ReLU activation.
            nn.ReLU(),

            # Output layer:
            # 64 values become 10 output scores.
            # One score for each digit from 0 through 9.
            nn.Linear(64, 10)
        )

    def forward(self, x):
        # Flatten the image before sending it into the network.
        x = self.flatten(x)

        # Send the flattened image through the layers.
        predictions = self.network(x)

        # Return the model's prediction scores.
        return predictions


# Create the neural-network object.
model = NeuralNetwork()

print(model)


# --------------------------------------------------
# 6. CREATE THE LOSS FUNCTION AND OPTIMIZER
# --------------------------------------------------

# CrossEntropyLoss measures how incorrect the predictions are.
loss_function = nn.CrossEntropyLoss()

# Adam adjusts the model's weights during training.
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# --------------------------------------------------
# 7. CREATE THE TRAINING FUNCTION
# --------------------------------------------------

def train_model(data_loader, model, loss_function, optimizer):

    # Put the model into training mode.
    model.train()

    # Keep track of the total loss.
    total_loss = 0

    # Loop through each batch.
    for batch_number, (images, labels) in enumerate(data_loader):

        # Send the images through the neural network.
        predictions = model(images)

        # Compare the predictions with the correct labels.
        loss = loss_function(predictions, labels)

        # Clear gradients left over from the previous batch.
        optimizer.zero_grad()

        # Calculate how each weight contributed to the error.
        loss.backward()

        # Adjust the weights to reduce the error.
        optimizer.step()

        # Add this batch's loss to the total.
        total_loss += loss.item()

        # Print progress every 100 batches.
        if batch_number % 100 == 0:
            print(
                f"Batch {batch_number}/{len(data_loader)} "
                f"Loss: {loss.item():.4f}"
            )

    # Calculate the average loss for the epoch.
    average_loss = total_loss / len(data_loader)

    return average_loss


# --------------------------------------------------
# 8. CREATE THE TESTING FUNCTION
# --------------------------------------------------

def test_model(data_loader, model, loss_function):

    # Put the model into evaluation mode.
    model.eval()

    total_loss = 0
    correct_predictions = 0
    total_images = 0

    # Turn off gradient calculations.
    # Gradients are only needed during training.
    with torch.no_grad():

        for images, labels in data_loader:

            # Get prediction scores.
            predictions = model(images)

            # Calculate the loss.
            loss = loss_function(predictions, labels)

            total_loss += loss.item()

            # Find the output with the highest score.
            predicted_labels = predictions.argmax(dim=1)

            # Count how many predictions were correct.
            correct_predictions += (
                predicted_labels == labels
            ).sum().item()

            # Count the number of images tested.
            total_images += labels.size(0)

    average_loss = total_loss / len(data_loader)

    accuracy = (
        correct_predictions / total_images
    ) * 100

    print(
        f"Test Loss: {average_loss:.4f} | "
        f"Accuracy: {accuracy:.2f}%"
    )

    return accuracy


# --------------------------------------------------
# 9. TRAIN THE MODEL
# --------------------------------------------------

# One epoch means the model sees the full training dataset once.
epochs = 5

for epoch in range(epochs):

    print(f"\nEpoch {epoch + 1}/{epochs}")

    average_training_loss = train_model(
        train_loader,
        model,
        loss_function,
        optimizer
    )

    print(
        f"Average Training Loss: "
        f"{average_training_loss:.4f}"
    )

    test_model(
        test_loader,
        model,
        loss_function
    )


# --------------------------------------------------
# 10. SAVE THE TRAINED MODEL
# --------------------------------------------------

torch.save(
    model.state_dict(),
    "mnist_model.pth"
)

print("\nTraining complete.")
print("Model saved as mnist_model.pth")


# --------------------------------------------------
# 11. TEST ONE INDIVIDUAL IMAGE
# --------------------------------------------------

test_image, correct_label = test_data[0]

# Add a batch dimension.
# Shape changes from [1, 28, 28] to [1, 1, 28, 28].
test_image_batch = test_image.unsqueeze(0)

# Turn off gradient calculations.
with torch.no_grad():

    prediction_scores = model(test_image_batch)

    predicted_label = prediction_scores.argmax(dim=1).item()


print("\nSingle Image Prediction")
print("Model prediction:", predicted_label)
print("Correct label:", correct_label)


# Display the tested image.
plt.imshow(test_image.squeeze(), cmap="gray")
plt.title(
    f"Prediction: {predicted_label} | "
    f"Correct: {correct_label}"
)
plt.axis("off")
plt.show()