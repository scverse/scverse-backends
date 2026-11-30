# API reference

## Public API

`BackendDispatcher` is the host-owned entry point. A host normally re-exports
these members:

| member | purpose |
| --- | --- |
| `backend_dispatch` | decorate a module-level function |
| `backend_class` | decorate a completely replaceable class |
| `settings` | select a default backend globally or in a context |
| `dispatched_functions` | all functions decorated with `backend_dispatch` |
| `get_backend(name)` | retrieve a discovered adapter |
| `available_backend_names()` | list registered canonical names and aliases |

```{eval-rst}
.. currentmodule:: scverse_backends

.. autosummary::
   :toctree: generated
   :nosignatures:

   BackendDispatcher
   Settings
```

`SCVERSE_TRUSTED_BACKENDS` and `SCVERSE_RESERVED_BACKENDS` are the default
`trusted_backends` and `reserved_backends` of `BackendDispatcher`.

## Testing utilities

```{eval-rst}
.. currentmodule:: scverse_backends.testing

.. autosummary::
   :toctree: generated
   :nosignatures:

   run_conformance
```
