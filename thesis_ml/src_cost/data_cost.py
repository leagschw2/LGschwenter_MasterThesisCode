
import pandas as pd
from config_cost import TRAIN_FILE, VAL_FILE, TEST_FILE

def load_train_val_test():
    train_df = pd.read_csv(TRAIN_FILE)
    val_df   = pd.read_csv(VAL_FILE)
    test_df  = pd.read_csv(TEST_FILE)
    return train_df, val_df, test_df
