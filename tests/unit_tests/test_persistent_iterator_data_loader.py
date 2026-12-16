from qusi.internal.persistent_iterator_data_loader import PersistentIteratorDataLoader


def test_persistent_iterator_data_loader_resumes_across_iterations():
    data_loader = PersistentIteratorDataLoader(range(4), batch_size=2)

    assert next(iter(data_loader)).tolist() == [0, 1]
    assert next(iter(data_loader)).tolist() == [2, 3]
