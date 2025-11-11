import os
import sys
import subprocess

def run_command(command, description):
    """Run a command and display its output"""
    print(f"\n{'='*60}")
    print(f"{description}")
    print('='*60)
    
    try:
        result = subprocess.run(
            command,
            shell=True,
            check=True,
            text=True,
            capture_output=False
        )
        print(f"✓ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ {description} failed with error code {e.returncode}")
        return False

def check_file_exists(filepath, description):
    """Check if a file exists"""
    if os.path.exists(filepath):
        print(f"✓ {description} exists")
        return True
    else:
        print(f"✗ {description} not found")
        return False

def main():
    print("="*60)
    print("NEWS CATEGORY CLASSIFIER - SETUP & RUN")
    print("="*60)
    
    # Check Python version
    print(f"\nPython version: {sys.version}")
    
    # Menu
    print("\n" + "="*60)
    print("SETUP MENU")
    print("="*60)
    print("1. Install dependencies (pip install -r requirements.txt)")
    print("2. Generate synthetic data")
    print("3. Train models (Naive Bayes & SVM)")
    print("4. Train LSTM model (Optional)")
    print("5. Test model predictions")
    print("6. Run Flask web application")
    print("7. Complete setup (steps 1-3)")
    print("8. Exit")
    
    while True:
        choice = input("\nEnter your choice (1-8): ").strip()
        
        if choice == '1':
            run_command('pip install -r requirements.txt', 'Installing dependencies')
            
        elif choice == '2':
            if check_file_exists('generate_data.py', 'generate_data.py'):
                run_command('python generate_data.py', 'Generating synthetic data')
                check_file_exists('synthetic_news.csv', 'synthetic_news.csv')
            
        elif choice == '3':
            if not check_file_exists('synthetic_news.csv', 'synthetic_news.csv'):
                print("\n⚠ Please generate synthetic data first (option 2)")
                continue
            run_command('python train_model.py', 'Training models')
            check_file_exists('model/saved_model.pkl', 'Trained model')
            
        elif choice == '4':
            if not check_file_exists('synthetic_news.csv', 'synthetic_news.csv'):
                print("\n⚠ Please generate synthetic data first (option 2)")
                continue
            print("\nNote: LSTM training may take several minutes...")
            run_command('python train_lstm.py', 'Training LSTM model')
            check_file_exists('model/lstm/best_lstm_model.h5', 'LSTM model')
            
        elif choice == '5':
            if not check_file_exists('model/saved_model.pkl', 'Trained model'):
                print("\n⚠ Please train models first (option 3)")
                continue
            run_command('python test_model.py', 'Testing model')
            
        elif choice == '6':
            if not check_file_exists('model/saved_model.pkl', 'Trained model'):
                print("\n⚠ Please train models first (option 3)")
                continue
            print("\n" + "="*60)
            print("Starting Flask web application")
            print("="*60)
            print("\nThe web app will open at: http://localhost:5000")
            print("Press Ctrl+C to stop the server\n")
            os.chdir('web')
            run_command('python app.py', 'Running Flask server')
            
        elif choice == '7':
            print("\n" + "="*60)
            print("COMPLETE SETUP")
            print("="*60)
            print("This will:")
            print("  1. Install dependencies")
            print("  2. Generate synthetic data")
            print("  3. Train models")
            print()
            confirm = input("Continue? (y/n): ").strip().lower()
            
            if confirm == 'y':
                if run_command('pip install -r requirements.txt', 'Installing dependencies'):
                    if run_command('python generate_data.py', 'Generating synthetic data'):
                        if run_command('python train_model.py', 'Training models'):
                            print("\n" + "="*60)
                            print("SETUP COMPLETE!")
                            print("="*60)
                            print("\nYou can now:")
                            print("  - Test predictions: python test_model.py")
                            print("  - Run web app: cd web && python app.py")
                            print("  - Train LSTM: python train_lstm.py")
                        
        elif choice == '8':
            print("\nExiting setup script. Goodbye!")
            break
            
        else:
            print("Invalid choice. Please enter a number between 1 and 8.")

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nSetup interrupted by user. Exiting...")
        sys.exit(0)
