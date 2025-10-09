import pytest
import pandas as pd
from pipeline import split_data, prepare_data
#makes the dataset reusable across all your tests.
#whene pytest execute a test with parameter data => pytest will automatically call this fixture (data)
@pytest.fixture
def data():
     data= pd.read_csv('data.csv')
     return data
def test_dimension(data):
     X_train, X_test, y_train, y_test = split_data(data)
     assert X_train.shape[0] == y_train.shape[0]
     assert X_test.shape[0] == y_test.shape[0]


def test_cleanless(data):
     result = prepare_data(data)
     assert not result.isnull().values.any()
     assert result.duplicated().values.sum()
     