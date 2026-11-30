# Dispatch contract

This page is the contract between a host function decorated with
`@backend_dispatch` and the same-named callable a backend exports.

## Selecting a backend

1. `backend=` on the call, else the host's `settings.backend`, else `"cpu"`.
2. `"cpu"` runs the host implementation without loading any backend.
3. Any other name or alias must resolve to a discovered backend; unknown and
   reserved names raise.

## Falling back to the host

The host implementation runs instead of the backend when:

- the backend exports nothing under the function's `__name__`, or
- the backend defines `can_dispatch(func_name, arguments)` and it returns a
  falsy value for this call.

`arguments` maps host parameter names to the values the caller passed;
parameters the caller left out are absent. A backend uses this hook to decline
inputs it cannot handle, for example data that lives in host memory when the
backend only accepts device arrays. Declined calls receive the caller's
arguments unchanged.

## Routing arguments

Arguments are bound against the host signature, then forwarded to the backend
**by name**. Positional order of the backend signature never matters.

| parameter | passed by the caller | left out |
| --- | --- | --- |
| in both signatures | forwarded | backend default applies |
| backend-only | forwarded | backend default applies |
| host-only, equal to the host default | dropped | dropped |
| host-only, any other value | `TypeError` | dropped |

A host-only parameter at a non-default value raises because the backend would
silently compute something else. The error names the parameters and suggests
`backend="cpu"`. A backend that can honour or safely ignore a host parameter,
such as `n_jobs`, accepts it in its own signature.

## Signatures and documentation

After discovery, backend-only parameters are added to the host signature as
keyword-only parameters and documented under `Other Parameters`, tagged with
the backend that provides them. See {doc}`host` and {doc}`backend`.
