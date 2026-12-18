"""Explicit offscreen rendering policy, with unchanged simulation dynamics.

The NVIDIA 596.49 / MuJoCo 3.3.7 environment produced 1-LSB RGB changes at
identical fixed states when shadows and four-sample MSAA were both enabled.
Disabling dithering alone did not resolve this. Zero offscreen MSAA retained
shadows and yielded exact replay in the retained local probes. This is a
renderer policy, not a claim of cross-driver or cross-platform bitwise identity.
It changes edge antialiasing. Published cohorts must use one matched policy;
earlier recorded observations must not be overwritten or silently replaced.
"""
from __future__ import annotations

import mujoco
from OpenGL import GL

from uav_uncertainty.study_simulation import StudySim


RENDER_POLICY = {
    'name': 'offscreen_no_msaa_no_dither_v1',
    'offsamples': 0,
    'dither': False,
    'shadow': 'MuJoCo default retained',
    'reflection': 'MuJoCo default retained',
    'scope': 'Local environment replay verification, no cross-platform guarantee',
}


class FixedPolicyRenderer(mujoco.Renderer):
    """Set dither on the correct context before every offscreen render."""

    def render(self, *, out=None):
        if self._gl_context is not None:
            self._gl_context.make_current()
        GL.glDisable(GL.GL_DITHER)
        return super().render(out=out)


class DeterministicStudySim(StudySim):
    """StudySim with a tested rendering policy, no altered physics or state."""

    render_policy = RENDER_POLICY

    def _get_renderer(self):
        if self._renderer is None:
            # Must precede MjrContext framebuffer allocation. This visual-only
            # model field is not read by mj_step or the motor controller.
            self.model.vis.quality.offsamples = 0
            self._renderer = FixedPolicyRenderer(
                self.model, height=self.config.height, width=self.config.width)
        return self._renderer
