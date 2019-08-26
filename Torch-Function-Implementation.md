Based on NEP 18, this document summarises the implementation of __torch_function__ protocol for PyTorch APIs.

# Background

1. [Pytorch Issues Page](https://github.com/pytorch/pytorch/issues/24015)
2. [NEP-18](https://www.numpy.org/neps/nep-0018-array-function-protocol.html)

# Dispatcher
1. Add a dispatch decorator to Pytorch methods.
2. The dispatcher then verifies function signature. It checks if the args supplied and args implemented are same, then the code is further executed.
3. Next step is generating the source of code compiling it to Python and injecting it as Public API.
4. The code generation checks for overloaded args. This means if the arg supplied has torch_function define and it handles the torch.operator API, it would use that implementation else it falls back to Torch implemetation.
Note that the return type would depend on the type of first arg supplied. See NEP - 18 for more such details.

Implementing the dispatcher

```python
def torch_function_dispatch(dispatcher, module=None, verify=True,
                            docs_from_dispatcher=False):
    def decorator(implementation):
        if verify:
            verify_matching_signatures(implementation, dispatcher)

        if docs_from_dispatcher:
            add_docstring(implementation, dispatcher.__doc__)

        # Equivalently, we could define this function directly instead of using
        # exec. This version has the advantage of giving the helper function a
        # more interpretable name. Otherwise, the original function does not
        # show up at all in many cases, e.g., if it's written in C++ or if the
        # dispatcher gets an invalid keyword argument.
        source = _wrapped_func_source.format(name=implementation.__name__)

        source_object = compile(
            source, filename='<__torch_function__ internals>', mode='exec')
        scope = {
            'implementation': implementation,
            'dispatcher': dispatcher,
            'functools': functools,
            'implement_torch_function': implement_torch_function,
        }
        exec(source_object, scope)

        public_api = scope[implementation.__name__]

        if module is not None:
            public_api.__module__ = module

        public_api._implementation = implementation

        return public_api

    return decorator
```  

# Dispatcher types

A dispatcher takes a list of args passed and returns them as the members of a tuple.

For example:

```
def gemm_dispatcher(input, mat2, out=None):
    return (input, mat2, out)
```

# Verify Function Signature


```
ArgSpec = collections.namedtuple('ArgSpec', 'args varargs keywords defaults')

def verify_matching_signatures(implementation, dispatcher):
    """Verify that a dispatcher function has the right signature."""
    implementation_spec = ArgSpec(*getargspec(implementation))
    dispatcher_spec = ArgSpec(*getargspec(dispatcher))

    if (implementation_spec.args != dispatcher_spec.args or
            implementation_spec.varargs != dispatcher_spec.varargs or
            implementation_spec.keywords != dispatcher_spec.keywords or
            (bool(implementation_spec.defaults) !=
             bool(dispatcher_spec.defaults)) or
            (implementation_spec.defaults is not None and
             len(implementation_spec.defaults) !=
             len(dispatcher_spec.defaults))):
        raise RuntimeError('implementation and dispatcher for %s have '
                           'different function signatures' % implementation)

    if implementation_spec.defaults is not None:
        if dispatcher_spec.defaults != (None,) * len(dispatcher_spec.defaults):
            raise RuntimeError('dispatcher functions can only use None for '
                               'default argument values')
```

# Codegeneration and injecting it to public API

```python
_wrapped_func_source = textwrap.dedent("""
    @functools.wraps(implementation)
    def {name}(*args, **kwargs):
        relevant_args = dispatcher(*args, **kwargs)
        return implement_torch_function(
            implementation, {name}, relevant_args, args, kwargs)
    """)
```


# torch_function_implementation

# DuckTensor example

Thecks if the args supplied and args implemented are same.

# Examples:
## Implementing torch.gemm routine

## Implementing torch.lu routine

# Tests

# Benchmarks



