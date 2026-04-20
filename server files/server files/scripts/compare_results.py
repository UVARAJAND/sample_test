from train import train_experiment
import torch

def run_comparison():
    print("=======================================================")
    print("  INNOVATION TEST: Lightweight Attention Block (LAB)   ")
    print("=======================================================")
    print("Hypothesis: LAB improves accuracy with correct negligible time cost.\n")
    
    # Configuration
    EPOCHS = 3  # Short test to prove concept quickly
    BATCH_SIZE = 128
    
    print(f"Running comparisons for {EPOCHS} epochs...\n")
    
    # 1. Run Baseline
    print(">> 1. Training BASELINE Model...")
    base_hist, _ = train_experiment('baseline', epochs=EPOCHS, batch_size=BATCH_SIZE, fast_debug=False)
    
    print("\n-------------------------------------------------------\n")
    
    # 2. Run Innovation
    print(">> 2. Training INNOVATION (LAB) Model...")
    lab_hist, _ = train_experiment('lab', epochs=EPOCHS, batch_size=BATCH_SIZE, fast_debug=False)
    
    print("\n=======================================================")
    print("                 FINAL RESULTS                         ")
    print("=======================================================")
    
    base_acc = base_hist['test_acc'][-1]
    lab_acc = lab_hist['test_acc'][-1]
    
    base_time = sum(base_hist['epoch_times'])
    lab_time = sum(lab_hist['epoch_times'])
    
    print(f"{'Metric':<20} | {'Baseline':<10} | {'Innovation (LAB)':<15} | {'Delta':<10}")
    print("-" * 65)
    print(f"{'Final Test Acc (%)':<20} | {base_acc:<10.2f} | {lab_acc:<15.2f} | {lab_acc - base_acc:+.2f}")
    print(f"{'Total Time (s)':<20} | {base_time:<10.2f} | {lab_time:<15.2f} | {lab_time - base_time:+.2f}")
    
    if lab_acc > base_acc:
        print("\n[SUCCESS] Innovation improved accuracy!")
    else:
        print("\n[NOTE] Innovation executed. (Note: Short training runs may vary heavily due to randomness).")
        
    print("=======================================================")

if __name__ == "__main__":
    run_comparison()
