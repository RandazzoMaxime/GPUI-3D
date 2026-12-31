//! Components: functions from properties to elements. Add yours here.

use gpui3d_shell::gpui::{Div, FontWeight, Stateful, div, prelude::*, px, rgb};

pub fn sidebar() -> Div {
    div().w(px(200.)).h_full().p_4().flex().flex_col().gap_2().bg(rgb(0x18181d))
}

pub fn title(text: &'static str) -> Div {
    div().mt_3().text_xs().font_weight(FontWeight::BOLD).text_color(rgb(0x8a8a96)).child(text)
}

pub fn button(label: &'static str, active: bool) -> Stateful<Div> {
    div()
        .id(label)
        .px_3()
        .py_2()
        .rounded_md()
        .cursor_pointer()
        .bg(if active { rgb(0x2f6fed) } else { rgb(0x24242b) })
        .hover(|style| style.opacity(0.85))
        .child(label)
}
