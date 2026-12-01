// The header: the DEEPX logo, the title, the language menu, the full screen button, the
// DX-M1 badge, and Quit (full screen only: in a window the title bar closes it).
import QtQuick
import QtQuick.Controls.Basic
import "Theme.js" as T
import "Strings.js" as S

Item {
    id: header
    property real s: 1
    property string lang: "en"
    property string backend: "cpp"
    property string fontFamily: ""
    property string resUrl: ""
    property string chipImagePath: ""
    property bool fullscreen: false
    property var mics: []          // app.mics: [{ id, name, usb }]
    property string mic: ""        // app.mic: the one in use
    signal languagePicked(string code)
    signal backendPicked(string code)
    signal stopAll()
    property bool busy: false   // a demo is followed: Stop All is shown
    signal micPicked(string id)
    signal micMenuOpening()
    signal toggleFullScreen()

    // "QHD 1944 · USB", "rockchip,es8388"
    function micLabel(m) {
        return m ? m.name + (m.usb ? " · USB" : "") : "";
    }
    signal quit()

    Rectangle { anchors { left: parent.left; right: parent.right; bottom: parent.bottom } height: 1; color: T.hairline }

    Image {
        id: logo
        anchors { left: parent.left; leftMargin: 40 * header.s; verticalCenter: parent.verticalCenter }
        source: header.resUrl !== "" ? header.resUrl + "deepx-logo.svg" : ""
        sourceSize.height: Math.round(28 * header.s)
        height: Math.round(28 * header.s)
        fillMode: Image.PreserveAspectFit
        // Qt draws SVG only with its svg image plugin; without it the official white wordmark PNG is shown instead
        onStatusChanged: if (status === Image.Error && header.resUrl !== "") source = header.resUrl + "deepx-logo-white.png"
    }
    Rectangle {
        id: divider
        anchors { left: logo.right; leftMargin: 24 * header.s; verticalCenter: parent.verticalCenter }
        width: 1; height: 44 * header.s; color: "#29FFFFFF"
    }
    Column {
        anchors { left: divider.right; leftMargin: 24 * header.s; verticalCenter: parent.verticalCenter }
        spacing: 3 * header.s
        Text { text: S.t("title", header.lang); color: T.ink; font.family: header.fontFamily; font.pixelSize: 26 * header.s; font.weight: Font.ExtraBold }
        Text { text: S.t("subtitle", header.lang); color: T.quiet; font.family: header.fontFamily; font.pixelSize: 14 * header.s }
    }

    Row {
        anchors { right: parent.right; rightMargin: 40 * header.s; verticalCenter: parent.verticalCenter }
        spacing: 16 * header.s

        // microphone menu, when there is more than one capture device: the one apps record from
        // (default: the USB microphone; remembered). Opening it looks at the devices again.
        ComboBox {
            id: micBox
            visible: header.mics.length > 1
            anchors.verticalCenter: parent.verticalCenter
            width: 190 * header.s; height: 40 * header.s
            model: header.mics
            readonly property int current: Math.max(0, header.mics.findIndex(m => m.id === header.mic))
            currentIndex: current
            displayText: header.mics.length > 0 ? header.micLabel(header.mics[current]) : ""
            onActivated: header.micPicked(header.mics[currentIndex].id)
            Connections { target: micBox.popup; function onAboutToShow() { header.micMenuOpening(); } }
            font.family: header.fontFamily
            font.pixelSize: 14 * header.s
            contentItem: Text {
                leftPadding: 36 * header.s
                rightPadding: 30 * header.s
                text: micBox.displayText
                font: micBox.font
                color: T.ink
                elide: Text.ElideRight
                verticalAlignment: Text.AlignVCenter
            }
            indicator: Text {
                x: micBox.width - width - 14 * header.s; anchors.verticalCenter: parent.verticalCenter
                text: "⌄"; color: T.cyan; font.pixelSize: 18 * header.s
            }
            background: Rectangle {
                radius: height / 2
                color: "transparent"
                border.color: micBox.hovered || micBox.popup.visible ? T.cyan : "#4D67E8F9"
                // a microphone: capsule, cradle and stand
                Canvas {
                    id: micIcon
                    x: 14 * header.s; anchors.verticalCenter: parent.verticalCenter
                    width: 14 * header.s; height: 16 * header.s
                    onWidthChanged: requestPaint()
                    onPaint: {
                        const c = getContext("2d"), w = width, h = height, lw = Math.max(1.4, w / 9);
                        c.reset();
                        c.strokeStyle = T.cyan; c.fillStyle = T.cyan; c.lineWidth = lw; c.lineCap = "round";
                        const cw = w * 0.42, ch = h * 0.56, cx = (w - cw) / 2;
                        c.beginPath(); c.roundedRect(cx, 0, cw, ch, cw / 2, cw / 2); c.fill();
                        c.beginPath(); c.arc(w / 2, ch * 0.62, w * 0.40, 0.15 * Math.PI, 0.85 * Math.PI); c.stroke();
                        c.beginPath(); c.moveTo(w / 2, ch * 0.62 + w * 0.40); c.lineTo(w / 2, h - lw / 2); c.stroke();
                    }
                }
            }
            delegate: ItemDelegate {
                width: micBox.popup.width - 2 * micBox.popup.padding
                height: 38 * header.s
                contentItem: Text {
                    text: header.micLabel(modelData)
                    font.family: header.fontFamily
                    font.pixelSize: 14 * header.s
                    font.weight: modelData.id === header.mic ? Font.DemiBold : Font.Normal
                    color: micBox.highlightedIndex === index ? "white" : T.ink
                    verticalAlignment: Text.AlignVCenter
                    leftPadding: 8 * header.s
                }
                background: Rectangle { color: micBox.highlightedIndex === index ? T.blue : "transparent"; radius: 8 * header.s }
            }
            popup.width: 280 * header.s
            popup.background: Rectangle { color: "#111827"; radius: 12 * header.s; border.color: "#29FFFFFF" }
        }

        // backend menu: C++ / Python (sets DX_BACKEND for launched scripts)
        ComboBox {
            id: backendBox
            anchors.verticalCenter: parent.verticalCenter
            width: 124 * header.s; height: 40 * header.s
            model: S.backends
            textRole: "name"
            currentIndex: Math.max(0, S.backends.findIndex(b => b.code === header.backend))
            onActivated: header.backendPicked(S.backends[currentIndex].code)
            font.family: header.fontFamily
            font.pixelSize: 14 * header.s
            contentItem: Text {
                leftPadding: 34 * header.s
                rightPadding: 26 * header.s
                text: backendBox.displayText
                font: backendBox.font
                color: T.ink
                verticalAlignment: Text.AlignVCenter
            }
            indicator: Text {
                x: backendBox.width - width - 14 * header.s; anchors.verticalCenter: parent.verticalCenter
                text: "⌄"; color: T.cyan; font.pixelSize: 18 * header.s
            }
            background: Rectangle {
                radius: height / 2
                color: "transparent"
                border.color: backendBox.hovered || backendBox.popup.visible ? T.cyan : "#4D67E8F9"
                Image {
                    anchors.fill: parent
                    z: -1
                    source: width > 0 ? T.grad(-1, "#1A22D3EE", "#1F2949FF", 100) : ""
                    sourceSize: Qt.size(width, height)
                }
                // code chevrons "</>" style icon
                Canvas {
                    id: backendIcon
                    x: 12 * header.s; anchors.verticalCenter: parent.verticalCenter
                    width: 15 * header.s; height: 15 * header.s
                    onWidthChanged: requestPaint()
                    onPaint: {
                        const c = getContext("2d"), w = width, h = height;
                        c.reset();
                        c.strokeStyle = T.cyan; c.lineWidth = Math.max(1.4, w / 9.5);
                        c.lineCap = "round"; c.lineJoin = "round";
                        c.beginPath();
                        c.moveTo(w * 0.34, h * 0.22); c.lineTo(w * 0.08, h * 0.50); c.lineTo(w * 0.34, h * 0.78);
                        c.stroke();
                        c.beginPath();
                        c.moveTo(w * 0.66, h * 0.22); c.lineTo(w * 0.92, h * 0.50); c.lineTo(w * 0.66, h * 0.78);
                        c.stroke();
                    }
                }
            }
            delegate: ItemDelegate {
                width: backendBox.width
                height: 38 * header.s
                contentItem: Text {
                    text: modelData.name
                    font.family: header.fontFamily
                    font.pixelSize: 14 * header.s
                    font.weight: modelData.code === header.backend ? Font.DemiBold : Font.Normal
                    color: backendBox.highlightedIndex === index ? "white" : T.ink
                    verticalAlignment: Text.AlignVCenter
                    leftPadding: 8 * header.s
                }
                background: Rectangle { color: backendBox.highlightedIndex === index ? T.blue : "transparent"; radius: 8 * header.s }
            }
            popup.background: Rectangle { color: "#111827"; radius: 12 * header.s; border.color: "#29FFFFFF" }
        }

        // language menu: English, 한국어, 日本語, 中文 (remembered)
        ComboBox {
            id: langBox
            anchors.verticalCenter: parent.verticalCenter
            width: 160 * header.s; height: 40 * header.s
            model: S.languages
            textRole: "name"
            currentIndex: Math.max(0, S.languages.findIndex(l => l.code === header.lang))
            onActivated: header.languagePicked(S.languages[currentIndex].code)
            font.family: header.fontFamily
            font.pixelSize: 15 * header.s
            contentItem: Text {
                leftPadding: 38 * header.s
                text: langBox.displayText
                font: langBox.font
                color: T.ink
                verticalAlignment: Text.AlignVCenter
            }
            indicator: Text {
                x: langBox.width - width - 14 * header.s; anchors.verticalCenter: parent.verticalCenter
                text: "⌄"; color: T.cyan; font.pixelSize: 18 * header.s
            }
            background: Rectangle {
                radius: height / 2
                color: "transparent"
                border.color: langBox.hovered || langBox.popup.visible ? T.cyan : "#4D67E8F9"
                // the faint cyan-to-violet wash, painted antialiased in C++ (smooth round ends)
                Image {
                    anchors.fill: parent
                    z: -1
                    source: width > 0 ? T.grad(-1, "#1A22D3EE", "#1F8B5CF6", 100) : ""
                    sourceSize: Qt.size(width, height)
                }
                // vector globe icon so it never falls back to a missing-emoji tofu box
                Canvas {
                    id: langIcon
                    x: 13 * header.s; anchors.verticalCenter: parent.verticalCenter
                    width: 16 * header.s; height: 16 * header.s
                    onWidthChanged: requestPaint()
                    onPaint: {
                        const c = getContext("2d"), w = width, h = height;
                        const cx = w / 2, cy = h / 2, r = Math.min(w, h) * 0.42;
                        c.reset();
                        c.strokeStyle = "#67E8F9"; c.lineWidth = Math.max(1.2, w / 12);
                        // outer circle
                        c.beginPath(); c.arc(cx, cy, r, 0, 2 * Math.PI); c.stroke();
                        // meridian ellipse
                        c.save(); c.translate(cx, cy); c.scale(0.48, 1.0);
                        c.beginPath(); c.arc(0, 0, r, 0, 2 * Math.PI); c.stroke();
                        c.restore();
                        // equator line
                        c.beginPath(); c.moveTo(cx - r, cy); c.lineTo(cx + r, cy); c.stroke();
                    }
                }
            }
            delegate: ItemDelegate {
                width: langBox.width
                height: 38 * header.s
                contentItem: Text {
                    text: modelData.name
                    font.family: S.fonts[modelData.code]
                    font.pixelSize: 15 * header.s
                    color: langBox.highlightedIndex === index ? "white" : T.ink
                    verticalAlignment: Text.AlignVCenter
                    leftPadding: 8 * header.s
                }
                background: Rectangle { color: langBox.highlightedIndex === index ? T.blue : "transparent"; radius: 8 * header.s }
            }
            popup.background: Rectangle { color: "#111827"; radius: 12 * header.s; border.color: "#29FFFFFF" }
        }

        // full screen <-> window
        Button {
            id: fsButton
            anchors.verticalCenter: parent.verticalCenter
            onClicked: header.toggleFullScreen()
            font.family: header.fontFamily
            font.pixelSize: 14 * header.s
            contentItem: Row {
                spacing: 8 * header.s
                // four corner marks: pointing out (go full screen) or in (back to a window)
                Canvas {
                    id: fsIcon
                    anchors.verticalCenter: parent.verticalCenter
                    width: 16 * header.s; height: width
                    property bool inward: header.fullscreen
                    onInwardChanged: requestPaint()
                    onWidthChanged: requestPaint()
                    onPaint: {
                        const c = getContext("2d"), w = width, k = w * 0.28, m = 1;
                        c.reset();
                        c.strokeStyle = T.cyan; c.lineWidth = Math.max(1.5, w / 9); c.lineCap = "round";
                        const corner = (x, y, dx, dy) => { c.beginPath(); c.moveTo(x + dx * k, y); c.lineTo(x, y); c.lineTo(x, y + dy * k); c.stroke(); };
                        if (!inward) {
                            corner(m, m, 1, 1); corner(w - m, m, -1, 1); corner(m, w - m, 1, -1); corner(w - m, w - m, -1, -1);
                        } else {
                            const a = w * 0.36, b = w - a;
                            corner(a, a, -1, -1); corner(b, a, 1, -1); corner(a, b, -1, 1); corner(b, b, 1, 1);
                        }
                    }
                }
                Text {
                    anchors.verticalCenter: parent.verticalCenter
                    text: S.t(header.fullscreen ? "windowed" : "fullscreen", header.lang)
                    font: fsButton.font
                    color: T.ink
                }
            }
            leftPadding: 16 * header.s; rightPadding: 16 * header.s
            background: Rectangle {
                implicitHeight: 40 * header.s
                radius: height / 2
                color: fsButton.down ? "#1F22D3EE" : fsButton.hovered ? "#1222D3EE" : "transparent"
                border.color: fsButton.hovered ? T.cyan : "#4D67E8F9"
            }
        }

        // running on the DX-M1: a divider like the one by the logo, the chip, its name.
        // The chip photo is cropped and its corners rounded in C++ (its own corners are dark),
        // with a hairline around it: no coloured frame behind it.
        Rectangle {
            anchors.verticalCenter: parent.verticalCenter
            width: 1; height: Math.round(44 * header.s); color: "#29FFFFFF"
        }
        Row {
            anchors.verticalCenter: parent.verticalCenter
            spacing: Math.round(12 * header.s)
            Item {
                id: chip
                anchors.verticalCenter: parent.verticalCenter
                width: Math.round(42 * header.s); height: width
                readonly property int radius: Math.round(8 * header.s)
                Image {
                    anchors.fill: parent
                    source: width > 0 && header.chipImagePath !== ""
                            ? "image://deepx/thumb/" + chip.radius + "/" + encodeURIComponent(header.chipImagePath) : ""
                    sourceSize: Qt.size(width, height)
                }
                Rectangle {
                    anchors.fill: parent
                    radius: chip.radius
                    color: "transparent"
                    border.color: "#33FFFFFF"
                    border.width: 1
                }
            }
            Column {
                anchors.verticalCenter: parent.verticalCenter
                spacing: Math.round(1 * header.s)
                Text { text: "Powered by"; color: T.quiet; font.family: header.fontFamily; font.pixelSize: 12 * header.s }
                Text { text: "DEEPX DX-M1"; color: T.ink; font.family: header.fontFamily; font.pixelSize: 16 * header.s; font.weight: Font.Bold }
            }
        }

        // the staff's Stop All: every demo, whichever card it came from (shown while one runs)
        Button {
            id: stopAllButton
            visible: header.busy
            anchors.verticalCenter: parent.verticalCenter
            text: "■  " + S.t("stopAll", header.lang)
            font.family: header.fontFamily
            font.pixelSize: 14 * header.s
            font.weight: Font.DemiBold
            onClicked: header.stopAll()
            contentItem: Text { text: stopAllButton.text; font: stopAllButton.font; color: T.ink; horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter }
            leftPadding: 16 * header.s; rightPadding: 16 * header.s
            background: Rectangle {
                implicitHeight: 40 * header.s; radius: height / 2
                color: stopAllButton.down ? "#33DB0F71" : stopAllButton.hovered ? "#22DB0F71" : "transparent"
                border.color: "#99DB0F71"
            }
        }

        Button {
            id: quitButton
            visible: header.fullscreen
            anchors.verticalCenter: parent.verticalCenter
            text: S.t("quit", header.lang)
            font.family: header.fontFamily
            font.pixelSize: 14 * header.s
            onClicked: header.quit()
            contentItem: Text { text: quitButton.text; font: quitButton.font; color: T.quiet; horizontalAlignment: Text.AlignHCenter; verticalAlignment: Text.AlignVCenter }
            background: Rectangle {
                implicitWidth: 80 * header.s; implicitHeight: 40 * header.s; radius: height / 2
                color: quitButton.hovered ? "#12FFFFFF" : "transparent"
                border.color: "#29FFFFFF"
            }
        }
    }
}
