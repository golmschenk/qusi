from torch.utils.data import DataLoader
from typing import TypeVar
from typing_extensions import override

_T_co = TypeVar('_T_co', covariant=True)


class PersistentIteratorDataLoader(DataLoader[_T_co]):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    @override
    def __iter__(self: DataLoader[_T_co]):
        if self._iterator is not None:
            return self._iterator
        iterator = DataLoader.__iter__(self)
        self._iterator = iterator
        return iterator
