import pandas as pd

# List of your files
files = ['train.csv', 'test.csv', 'valid.csv']

for file in files:
    try:
        # Load the file
        df = pd.read_csv(file)
        
        # 1. Swap the columns (Statement first, Label second)
        df = df[['Statement', 'Label']]
        
        # 2. (Optional) Fix Labels to be simple integers if needed (False=0, True=1)
        # This is often safer for ML models. Uncomment if you still have issues:
        # df['Label'] = df['Label'].astype(int) 
        
        # Save it back
        df.to_csv(file, index=False)
        print(f"Fixed {file}: Column order is now Statement -> Label")
        
    except Exception as e:
        print(f"Could not fix {file}: {e}")