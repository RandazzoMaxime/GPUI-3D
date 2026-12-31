//! GPUI-3D: fingers as a mouse, for phones and tablets.
//!
//! One finger is the left button. Two fingers scroll: by their common move, or by the
//! change of their distance when that is larger (a pinch, which zooms what zooms on
//! scroll). Once a second finger lands, nothing is a click until every finger is up.

use winit::dpi::PhysicalPosition;
use winit::event::{DeviceId, ElementState, MouseButton, MouseScrollDelta, TouchPhase, WindowEvent};

type Point = PhysicalPosition<f64>;

/// What a mouse would have done.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum MouseLike {
    Move(Point),
    Press,
    Release,
    Leave,
    /// In physical pixels.
    Scroll(f64, f64),
}

impl MouseLike {
    #[cfg_attr(not(gpui_mobile), allow(dead_code))]
    pub(crate) fn into_window_event(self, device_id: DeviceId) -> WindowEvent {
        let left = |state| WindowEvent::MouseInput { device_id, state, button: MouseButton::Left };
        match self {
            Self::Move(position) => WindowEvent::CursorMoved { device_id, position },
            Self::Press => left(ElementState::Pressed),
            Self::Release => left(ElementState::Released),
            Self::Leave => WindowEvent::CursorLeft { device_id },
            Self::Scroll(x, y) => WindowEvent::MouseWheel {
                device_id,
                delta: MouseScrollDelta::PixelDelta(Point::new(x, y)),
                phase: TouchPhase::Moved,
            },
        }
    }
}

#[derive(Default)]
pub(crate) struct TouchMouse {
    fingers: Vec<(u64, Point)>,
    pressed: bool,
    scrolling: bool,
}

impl TouchMouse {
    pub(crate) fn touch(&mut self, finger: u64, phase: TouchPhase, at: Point) -> Vec<MouseLike> {
        match phase {
            TouchPhase::Started => self.down(finger, at),
            TouchPhase::Moved => self.moved(finger, at),
            TouchPhase::Ended | TouchPhase::Cancelled => self.up(finger),
        }
    }

    fn down(&mut self, finger: u64, at: Point) -> Vec<MouseLike> {
        self.fingers.push((finger, at));
        if self.fingers.len() == 1 {
            self.pressed = true;
            return vec![MouseLike::Move(at), MouseLike::Press];
        }
        self.scrolling = true;
        if std::mem::take(&mut self.pressed) { vec![MouseLike::Release] } else { Vec::new() }
    }

    fn moved(&mut self, finger: u64, at: Point) -> Vec<MouseLike> {
        let before = self.two();
        let Some(known) = self.fingers.iter_mut().find(|(id, _)| *id == finger) else { return Vec::new() };
        known.1 = at;
        if !self.scrolling {
            return vec![MouseLike::Move(at)];
        }
        let (Some((a, b)), Some((c, d))) = (before, self.two()) else { return Vec::new() };
        let pan = ((c.x + d.x - a.x - b.x) / 2.0, (c.y + d.y - a.y - b.y) / 2.0);
        let pinch = (c.x - d.x).hypot(c.y - d.y) - (a.x - b.x).hypot(a.y - b.y);
        if pinch.abs() > pan.0.hypot(pan.1) {
            vec![MouseLike::Scroll(0.0, pinch)]
        } else {
            vec![MouseLike::Scroll(pan.0, pan.1)]
        }
    }

    fn up(&mut self, finger: u64) -> Vec<MouseLike> {
        self.fingers.retain(|(id, _)| *id != finger);
        if !self.fingers.is_empty() {
            return Vec::new();
        }
        self.scrolling = false;
        // A finger that left hovers nothing.
        if std::mem::take(&mut self.pressed) {
            vec![MouseLike::Release, MouseLike::Leave]
        } else {
            vec![MouseLike::Leave]
        }
    }

    fn two(&self) -> Option<(Point, Point)> {
        Some((self.fingers.first()?.1, self.fingers.get(1)?.1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use TouchPhase::{Ended, Moved, Started};

    fn at(x: f64, y: f64) -> Point {
        Point::new(x, y)
    }

    #[test]
    fn one_finger_drags_like_the_left_button() {
        let mut touch = TouchMouse::default();
        assert_eq!(touch.touch(1, Started, at(5.0, 5.0)), [MouseLike::Move(at(5.0, 5.0)), MouseLike::Press]);
        assert_eq!(touch.touch(1, Moved, at(9.0, 5.0)), [MouseLike::Move(at(9.0, 5.0))]);
        assert_eq!(touch.touch(1, Ended, at(9.0, 5.0)), [MouseLike::Release, MouseLike::Leave]);
    }

    #[test]
    fn a_pinch_scrolls_and_never_clicks() {
        let mut touch = TouchMouse::default();
        touch.touch(1, Started, at(100.0, 100.0));
        assert_eq!(touch.touch(2, Started, at(200.0, 100.0)), [MouseLike::Release], "the drag ends");
        assert_eq!(touch.touch(2, Moved, at(230.0, 100.0)), [MouseLike::Scroll(0.0, 30.0)]);
        assert_eq!(touch.touch(2, Ended, at(230.0, 100.0)), []);
        assert_eq!(touch.touch(1, Moved, at(0.0, 0.0)), [], "the finger left behind drags nothing");
        assert_eq!(touch.touch(1, Ended, at(0.0, 0.0)), [MouseLike::Leave]);
        assert_eq!(touch.touch(3, Started, at(1.0, 1.0)).len(), 2, "the next finger is a mouse again");
    }

    #[test]
    fn two_fingers_together_pan() {
        let mut touch = TouchMouse::default();
        touch.touch(1, Started, at(0.0, 0.0));
        touch.touch(2, Started, at(100.0, 0.0));
        // Fingers report one after the other: the sum of both reports is the pan.
        let mut total = 0.0;
        for (finger, x) in [(1, 0.0), (2, 100.0)] {
            for out in touch.touch(finger, Moved, at(x, 40.0)) {
                if let MouseLike::Scroll(_, y) = out {
                    total += y;
                }
            }
        }
        assert!((total - 40.0).abs() < 8.0, "{total}");
    }
}
