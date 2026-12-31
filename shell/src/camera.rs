//! Orbit camera and the matrices engines need.

use glam::{Mat4, Vec3};

/// Vertical field of view of [`Scene::view_proj`].
pub const FOV_Y: f32 = std::f32::consts::FRAC_PI_4;
pub const NEAR: f32 = 0.1;
pub const FAR: f32 = 100.0;

/// Looks at `target` from `distance`, turned by `yaw` and `pitch` (radians). Y is up.
#[derive(Clone, Copy, Debug)]
pub struct OrbitCamera {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub target: [f32; 3],
    /// Lowest pitch a drag can reach: raise it to stay above a ground plane.
    pub min_pitch: f32,
    pub max_distance: f32,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self { yaw: 0.6, pitch: 0.4, distance: 3.0, target: [0.0; 3], min_pitch: -1.5, max_distance: 20.0 }
    }
}

impl OrbitCamera {
    pub(crate) fn orbit(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * 0.01;
        self.pitch = (self.pitch + dy * 0.01).clamp(self.min_pitch, 1.5);
    }

    /// Positive `dy` moves closer.
    pub(crate) fn zoom(&mut self, dy: f32) {
        self.distance = (self.distance * (-dy * 0.002).exp()).clamp(1.2, self.max_distance);
    }

    pub fn eye(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        Vec3::from(self.target) + Vec3::new(sy * cp, sp, cy * cp) * self.distance
    }
}

/// What the shell hands an engine for one frame.
#[derive(Clone, Debug)]
pub struct Scene {
    pub camera: OrbitCamera,
    /// Seconds since the engine started (frozen by `GPUI3D_TIME`).
    pub time: f32,
    /// One value per slider of [`crate::Renderer::sliders`], in the same order.
    pub params: Vec<f32>,
}

impl Scene {
    /// World to clip space, depth 0..1 (wgpu, Vulkan, Direct3D and Metal alike).
    pub fn view_proj(&self, width: u32, height: u32) -> Mat4 {
        self.proj(width, height) * self.view()
    }

    pub fn view(&self) -> Mat4 {
        Mat4::look_at_rh(self.camera.eye(), self.camera.target.into(), Vec3::Y)
    }

    pub fn proj(&self, width: u32, height: u32) -> Mat4 {
        Mat4::perspective_rh(FOV_Y, width as f32 / height.max(1) as f32, NEAR, FAR)
    }

    /// The spinning cube of the starter engines, in clip space.
    pub fn mvp(&self, width: u32, height: u32) -> [[f32; 4]; 4] {
        let model = Mat4::from_rotation_y(self.time * 0.8) * Mat4::from_rotation_x(self.time * 0.5);
        (self.view_proj(width, height) * model).to_cols_array_2d()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_camera_stays_within_its_bounds() {
        let mut camera = OrbitCamera::default();
        camera.orbit(0.0, 10_000.0);
        assert_eq!(camera.pitch, 1.5, "never over the pole");
        camera.zoom(-1e6);
        assert_eq!(camera.distance, camera.max_distance);
        camera.zoom(1e6);
        assert_eq!(camera.distance, 1.2);
        assert!((camera.eye().length() - 1.2).abs() < 1e-5, "the eye is `distance` away from the target");
    }

    #[test]
    fn the_target_is_at_the_centre_of_the_image() {
        let camera = OrbitCamera { target: [1.0, 2.0, 3.0], ..Default::default() };
        let scene = Scene { camera, time: 0.0, params: Vec::new() };
        let clip = scene.view_proj(640, 480) * Vec3::from(camera.target).extend(1.0);
        assert!((clip.x / clip.w).abs() < 1e-5 && (clip.y / clip.w).abs() < 1e-5);
        assert!((0.0..1.0).contains(&(clip.z / clip.w)));
    }
}
