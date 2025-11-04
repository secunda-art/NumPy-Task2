import numpy as np

from exercises import *


def test_inverse_matrix():
    A = np.array([[2., 0.], [0., 2.]])
    answer = inverse_matrix(A)
    assert np.allclose(np.dot(A, answer), np.eye(2))

    A = np.array([[0., 0.], [1., 5.]])
    answer = inverse_matrix(A)
    assert answer == None
    
def test_sort_by_row():
    input = np.array([
        [31, 40, 76],
        [89, 17, 19],
        [55, 127, 6]
    ])
    
    expected = np.array([
        [40, 76, 31],
        [17, 19, 89],
        [127, 6, 55]
    ])
    answer = sort_by_row(input)
    assert np.allclose(expected, answer)

    input = np.array([
        [51, -40, 7],
        [32, 11, 54],
        [15, 135, 1]
    ])
    
    expected = np.array([
        [-40, 51, 7],
        [11, 32, 54],
        [135, 15, 1]
    ])
    answer = sort_by_row(input)
    assert np.allclose(expected, answer)

def test_crop():
    input = np.array([
        [3  , 6,  9, 12], 
        [15 ,18, 21, 24], 
        [27 ,30, 33, 36], 
        [39 ,42, 45, 48], 
        [51 ,54, 57, 60]
    ])
    
    expected = np.array([
        [ 6, 12], 
        [30, 36], 
        [54, 60]
    ])
    answer = crop(input)
    assert np.allclose(expected, answer)

    input = np.array([
        [51, -40, 7],
        [32, 11, 54],
        [15, 135, 1]
    ])
    
    expected = np.array([
        [-40],
        [135]
    ])
    answer = crop(input)
    assert np.allclose(expected, answer)

def test_unique_rows():
    arr1 = np.array([
        [1, 1, 1],
        [2, 2, 2],
        [1, 1, 1]
    ])
    res1 = np.array([
        [1, 1, 1],
        [2, 2, 2]
    ])
    assert isinstance(unique_rows(arr1), np.ndarray)
    exp1 = unique_rows(arr1)
    assert np.allclose( exp1[np.argsort(exp1[:,0])], res1[np.argsort(res1[:,0])] )
    arr2 = np.array([
        [3,2,3,3,4],
        [1,1,1,1,2],
        [1,1,1,1,2]
    ])
    res2 = np.array([
        [3,2,3,3,4],
        [1,1,1,1,2]
    ])
    exp2 = unique_rows(arr2)
    assert np.allclose( exp2[np.argsort(exp2[:,0])], res2[np.argsort(res2[:,0])] )
    arr3 = np.array([
        [70, 15, 20, 55, 99, -100],
        [4, 8, 15, 16, 23, 42],
        [4, 8, 15, 16, 23, 42],
        [70, 15, 20, 55, 99, -100],
        [4, 8, 15, 16, 23, 42],
        [4, 8, 15, 16, 23, 42],
        [4, 8, 15, 16, 23, 42],
        [4, 8, 15, 16, 23, 42],
        [70, 15, 20, 55, 99, -100],
        [4, 8, 15, 16, 23, 42],
        [4, 8, 15, 16, 23, 42],
        [4, 8, 15, 16, 23, 42],
        [4, 8, 15, 16, 23, 42],
        [4, 8, 15, 16, 23, 42],
        [4, 8, 15, 16, 23, 42],
        [70, 15, 20, 55, 99, -100],
        [70, 15, 20, 55, 99, -100],
        [70, 15, 20, 55, 99, -100],
        [70, 15, 20, 55, 99, -100],
        [71, 15, 20, -100, 87, 55],
    ])
    res3 = np.array([
        [70, 15, 20, 55, 99, -100],
        [4, 8, 15, 16, 23, 42],
        [71, 15, 20, -100, 87, 55],
    ])
    exp3 = unique_rows(arr3)
    assert np.allclose( exp3[np.argsort(exp3[:,0])], res3[np.argsort(res3[:,0])] )
    arr4 = np.array([
        ['russia'],
        ['ukraine'],
        ['france'],
        ['russia'],
        ['england'],
    ])
    res4 = np.array([
        ['russia'],
        ['england'],
        ['ukraine'],
        ['france']
    ])
    exp4 = unique_rows(arr4)
    assert np.all( exp4[np.argsort(exp4[:,0])] == res4[np.argsort(res4[:,0])] )
    
def test_get_positive_subarray():
    input = np.array(
        [0  , -1,  1, -1, 12 , -0.5, 5.5, -1.5], 
    )
    
    expected = np.array(
        [1, 12, 5.5]
    )
    answer = get_positive_subarray(input)
    assert np.allclose(expected, answer)
    
    input = np.array([
        -40, -7, -1, 0
    ])
    
    expected = np.array([])
    answer = get_positive_subarray(input)
    assert np.allclose(expected, answer)
        
def test_stop_negative():
    arr1 = np.array([
        1, 2, 3, -1, -2
    ])
    exp1 = stop_negative(arr1)
    assert not(exp1)
    arr2 = np.array([
        [1, 2, 3], [-1, 1, 0], [-2, 3, 3]
    ])
    assert not(stop_negative(arr2))
    arr3 = np.array([
        [1, 2, 3], [18, 1, 0], [2, 5, 3]
    ])
    assert stop_negative(arr3)

def test_change_column():
    input = np.array([
        [31, 40, 76],
        [89, 17, 19],
        [55, 127, 6]
    ])
    
    expected = np.array([
        [0, 40, 76],
        [0, 17, 19],
        [0, 127, 6]  
    ])

    answer = change_column(input, np.zeros(3))
    assert np.allclose(expected, answer)
    assert expected.shape == answer.shape

    input = np.array([
        [51, -40, 7],
        [32, 11, 54],
        [15, 135, 1]
    ])
    
    expected = np.array([
        [1, -40, 7],
        [1, 11, 54],
        [1, 135, 1]
    ])
    answer = change_column(input, np.ones(3))
    assert np.allclose(expected, answer)
    assert expected.shape == answer.shape

def test_shift_and_stretch():
    input = np.random.rand(10000)
    answer = shift_and_stretch(input, 0, 10.0)
    assert np.allclose(answer.mean(), 0)
    assert input.shape == answer.shape
    assert np.logical_and(answer>-5.05, answer<5.05).all() 
    

    input = np.random.rand(10000)
    answer = shift_and_stretch(input, 0.5, 0.5)
    assert input.shape == answer.shape
    assert np.allclose(answer.mean(), 0.5)
    assert np.logical_and(answer>0.2, answer<0.8).all() 

    
def test_most_frequent_val():
    input = np.array(['orange', 'black', 'green', 'black', 'orange'])
    answer = most_frequent_val(input)
    assert 'orange' in answer
    assert 'black' in answer
    assert answer.shape == (2,)
    
    input = np.array([0, 1, -1, 5, 4, -1])
    answer = most_frequent_val(input)
    assert answer == np.array([-1])
    
    
def test_repeat():
    input = np.array([1, -1, 5])
    answer = repeat(input)
    expected = np.array([1, 1, -1, -1, 5, 5, 1, -1, 5, 1, -1, 5])
    assert np.allclose(expected, answer)
    assert answer.shape == expected.shape
    
    input = np.array(['hello', 'world'])
    answer = repeat(input)
    expected = np.array(['hello', 'hello', 'world', 'world', 'hello', 'world', 'hello', 'world'])
    assert (expected == answer).all()
    assert answer.shape == expected.shape
    
    