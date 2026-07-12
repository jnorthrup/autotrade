import sys
from unittest.mock import MagicMock

# Mock dependencies only if they are not available in the environment.
# This prevents breaking the environment if these libraries are actually installed,
# but allows tests to run in restricted environments.

def mock_if_missing(module_name):
    if module_name not in sys.modules:
        try:
            __import__(module_name)
        except ImportError:
            sys.modules[module_name] = MagicMock()

for module in ['pandas', 'numpy', 'torch', 'torch.nn', 'torch.nn.functional', 'torch.optim', 'duckdb', 'coinbase', 'coinbase.rest', 'dotenv', 'zstandard', 'schedule', 'requests', 'flask']:
    mock_if_missing(module)

# Special handling for torch since it's used extensively in model.py
if isinstance(sys.modules.get('torch'), MagicMock):
    torch = sys.modules['torch']
    torch.Tensor = MagicMock
    torch.device = MagicMock
    torch.nn.Module = MagicMock
    torch.nn.Parameter = MagicMock
    torch.nn.Linear = MagicMock
    torch.nn.Embedding = MagicMock
    torch.nn.ModuleList = MagicMock
