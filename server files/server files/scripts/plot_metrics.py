import matplotlib.pyplot as plt
import csv
import os

def plot_training_curves(log_file='training_log.csv'):
    if not os.path.exists(log_file):
        print(f"Error: {log_file} not found. Please run train.py first.")
        return

    epochs = []
    baseline_acc = []
    baseline_loss = []
    lab_acc = []
    lab_loss = []

    with open(log_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row['epoch']))
            baseline_acc.append(float(row['baseline_acc']))
            baseline_loss.append(float(row['baseline_loss']))
            lab_acc.append(float(row['lab_acc']))
            lab_loss.append(float(row['lab_loss']))

    # Plot Accuracy
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, baseline_acc, 'r--o', label='Baseline (ResNet-18)')
    plt.plot(epochs, lab_acc, 'b-o', label='Innovation (LAB)')
    plt.title('Validation Accuracy vs. Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)
    plt.savefig('plot_accuracy.png')
    print("Saved plot_accuracy.png")

    # Plot Loss
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, baseline_loss, 'r--o', label='Baseline Loss')
    plt.plot(epochs, lab_loss, 'b-o', label='Innovation Loss')
    plt.title('Training Loss vs. Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('plot_loss.png')
    print("Saved plot_loss.png")

if __name__ == "__main__":
    plot_training_curves()
