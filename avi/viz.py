from IPython.display import display
from ipywidgets import IntSlider, interact


def animate_slider(states, state_callback=None):
    def view_frame(idx):
        state = states[idx]
        if state_callback is not None:
            state_callback(state)
        display(state)

    return interact(view_frame, idx=IntSlider(min=0, max=len(states) - 1, step=1, value=0))
