.pragma library
// The launcher's colours, from the DEEPX Brand Identity Guideline (brand.pdf):
//  - the main gradient runs from black to the DEEPX blue (#2546FA), and the brand images are
//    blue light on black: the launcher is black with blue light;
//  - the colour table (p.14) has four families of four steps: blue, violet, warm, green;
//  - "Bright gradient 1" runs violet -> blue, "Bright gradient 4" green -> blue.
// Each card category takes one family (GenAI + Vision AI takes the warm one, orange), so the
// categories read apart at a glance while every gradient still ends in the DEEPX blue:
//   vision  the main gradient's blue end (#1332A5 -> #2949FF), cyan frame at rest
//   genai   Bright gradient 1 (violet -> blue)
//   tool    Bright gradient 4 (green -> blue)
//   hybrid  the warm family's orange (#FF7300) -> blue
// Sizes are not here: every size is a number of pixels on the 1800x1000 reference canvas,
// times the window's scale (Main.qml, s).

// ---- brand colours ----
var blue = "#2949FF";       // primary colour as shown on screen (p.14; print spec RGB 10 81 196)
var blueDeep = "#1332A5";
var cyan = "#00D7F4";
var cyanLight = "#B1F7FC";
var violet = "#C500F3";
var violetMid = "#C76FDD";
var violetLight = "#E1C3F4";
var green = "#00B878";
var mint = "#00F5A0";
var mintLight = "#80FACF";
var yellow = "#FBCD06";
var orange = "#FF7300";
var pink = "#DB0F71";

// ---- surfaces and words ----
var bg = "#010104";         // the black end of the main gradient
var ink = "#F5F7FC";        // words
var quiet = "#9AA3B5";      // secondary words
var dim = "#5F687A";        // hints
var hairline = "#17FFFFFF"; // rules between the header, the board and the status line

// status colours
var ok = mint;
var busy = yellow;
var error = pink;

// ---- card categories ----
// from -> to: the category gradient (frame on hover and while running, start buttons);
// edge: the frame at rest; fade: the deep tint of the light fade over the thumbnail's lower
// part (DemoCard.qml sets how strong); chip / chipEdge: the category label.
var category = {
    vision: { from: blueDeep, to: blue, edge: "#8C00D7F4", fade: "#071A66", chip: cyanLight, chipEdge: "#9900D7F4" },
    genai:  { from: violet, to: blue, edge: "#8CC500F3", fade: "#28085A", chip: violetLight, chipEdge: "#99C76FDD" },
    tool:   { from: green, to: blue, edge: "#8C00B878", fade: "#05332D", chip: mintLight, chipEdge: "#9900B878" },
    // GenAI + Vision AI (an LLM and a vision model on the NPU together): the warm family's
    // orange, its gradient ending in the DEEPX blue like the others; a softer frame at rest
    hybrid: { from: orange, to: blue, edge: "#66FF7300", fade: "#2A1408", chip: yellow, chipEdge: "#80FF7300" },
};

// the small dark plate under the words on a card (name and description, chip, status)
var plate = "#99020308";   // 60 % opaque

// A rounded rectangle filled with a horizontal gradient, painted antialiased in C++
// (image://deepx/grad): the software renderer leaves gradient-filled rounded Rectangles jagged.
// radius -1 = a pill; toAt = where "to" is reached, in % of the width; colours "#RRGGBB" or "#AARRGGBB".
function grad(radius, from, to, toAt) {
    return "image://deepx/grad/" + Math.round(radius) + "/" + String(from).replace("#", "") + "/"
        + String(to).replace("#", "") + "/" + Math.round(toAt === undefined ? 100 : toAt);
}

function style(name) {
    return category[name] || category.vision;
}

// the reference canvas the layout is drawn for
var refWidth = 1800;
var refHeight = 1000;
