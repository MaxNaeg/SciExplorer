
import sys
import io
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp
import numpy as np
import matplotlib
import scipy
import sklearn
from sciexplorer.tools.tool_utils import exec_with_error_line, get_image

SHOW_PLOTS = True

def plot_from_code(_fields:dict, code: str) -> dict:
    """
    Execute python code that produces a plot from one or more previously saved arrays.
    The following variables are available during evaluation:
        all previously saved fields with their previously stated result_key as variable names (as global variables).
    You may use the following libraries:
        matplotlib: for plotting.
        matplotlib.pyplot as plt: for plotting.
        jax: for numerical operations.
        jax.numpy: for numerical operations.
        numpy: for numerical operations.
    Consider using plt.tight_layout() at the end of your code to make sure that all parts of the plot are visible.
    DO NOT call plt.show() in your code.
    Args:
        code: python code that produces a plot.
    Returns:
        Image
    """
    try:
        globals_dict = _fields | {'matplotlib': matplotlib, 'plt': plt, 'jax': jax, 'jnp': jnp, 'np': np}
        globals_dict = exec_with_error_line(code, globals_dict)
        Image = get_image()
        if SHOW_PLOTS:
            plt.show()
        return {'image': Image}
    finally: # since there is no except, the error gets propagated, but we can still make sure that plt.close('all') is called
        try:
            plt.close('all')
        except Exception:
            pass

def execute_code(_fields:dict, code: str) -> dict:
    """ Evaluate python code.
        This code can be e.g. be used to transform the previously saved fields or to calculate or save new fields.
        You can not see any plots created with this tool. Nor do you have access to figures saved with this tool, so use plot_from_code for visualizations.
        Print statements are captured and returned in the result under the result_key 'stdout'.
        The following variables are available during evaluation:
            all previously saved fields with their previously stated result_key as variable names (as global variables).
            jax: jax for numerical operations.
            jnp: jax.numpy for numerical operations.
            np: numpy for numerical operations.
            scipy: scipy for numerical operations including optimization and solving differential equations.
            sklearn: scikit-learn.
        IMPORTANT: Your code must set the variable 'result' to a dictionary in the end which should contain the newly generated data, for example: result={'<result_key>': <data>, ...}.
        Args:
            code: python code that sets the result variable to a dictionary containing some newly generated data.
        Returns:
            The result dictionary.
        """
    globals_dict = _fields | {'result': None, 'jax': jax, 'jnp': jnp, 'np': np, 'scipy': scipy, 'sklearn': sklearn, 'numpy': np}

    captured_output = io.StringIO()
    old_stdout = sys.stdout
    stdout = ''
    try:
        sys.stdout = captured_output
        globals_dict = exec_with_error_line(code, globals_dict)
    except Exception as e:
        stdout = captured_output.getvalue()
        return {
            'error': str(e),
            'stdout': stdout,
        }
    finally:
        stdout = captured_output.getvalue()
        sys.stdout = old_stdout
        captured_output.close()
        try: 
            import matplotlib.pyplot as plt
            plt.close('all') # close any open plots, just in case; avoids possible memory leaks in long runs
        except Exception:
            pass

    if globals_dict['result'] is None:
        #raise ValueError("The code did not set the result variable.")
        return {
            'error': str(ValueError("The code did not set the result variable.")),
            'stdout': stdout,
        }
    if not isinstance(globals_dict['result'], dict):
        #raise ValueError("The result variable must be a dictionary.")
        return {
            'error': str(ValueError("The code did not set the result variable to a dictionary.")),
            'stdout': stdout,
        }

    # Attach captured output to the result
    globals_dict['result']['stdout'] = stdout
    return globals_dict['result']


