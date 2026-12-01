// The loading panel: while a Gen AI demo loads its model onto the NPU (LoadMonitor), the board
// dims and this panel says how far it has got: a ring for the NPU memory filled so far, the
// steps (server start, model load, warm-up), the size and the time left, and Stop.
//
// DEEPX brand (brand.pdf): black with blue light; the frame and the ring in the category's
// gradient (Gen AI: Bright gradient 1, violet -> DEEPX blue); the white wordmark on the dark
// panel with clear space of half its height around it (p.4, p.14); Pretendard ExtraBold for the
// headline and Regular for the body (p.16-17). No effects on the logo, no glow.
//
// Light on the CPU: the ring is a Canvas painted only when the number changes (twice a second;
// the eased step in between is drawn at 20 frames a second, and only while it moves).
import QtQuick
import "Theme.js" as T
import "Strings.js" as S

Item {
    id: root
    property real s: 1
    property string lang: "en"
    property string fontFamily: ""
    property string resUrl: ""
    property var loading: ({})          // LoadMonitor.loading
    property string phase: ""            // the launcher's phase for it (waiting, preparing, starting…)
    property var style: T.style("genai")
    signal stopRequested(string itemId)

    readonly property bool shown: !!loading.active
    readonly property string stage: loading.stage || "prepare"
    readonly property real fraction: loading.fraction === undefined ? -1 : loading.fraction
    readonly property bool known: fraction >= 0
    readonly property string headFont: lang === "en" || lang === "ko" ? "Pretendard" : fontFamily

    visible: opacity > 0
    opacity: shown ? 1 : 0
    Behavior on opacity { NumberAnimation { duration: 220; easing.type: Easing.OutCubic } }

    function gb(mb) { return (mb / 1024).toFixed(1); }
    function subtitle() {
        if (stage === "prepare")
            return S.t(phase === "waiting" ? "waiting" : "preparing", lang);
        var parts = [];
        if (loading.model) parts.push(loading.model);
        var mb = loading.loadedMB || 0, total = loading.expectMB || 0;
        if (total > 0) parts.push(gb(mb) + " / " + gb(total) + " GB");
        else if (mb > 0) parts.push(gb(mb) + " GB");
        if (loading.etaSec > 0) parts.push(S.t("etaSec", lang, Math.round(loading.etaSec)));
        return parts.join("   ·   ");
    }

    // ---- the board dims to the black of the main gradient; clicks stay on the panel ----
    Rectangle {
        anchors.fill: parent
        color: "#D9010104"
        MouseArea { anchors.fill: parent; hoverEnabled: true }
    }

    // ---- the panel: a 1.5 px frame in the category gradient around a near-black plate ----
    Item {
        id: panel
        anchors.centerIn: parent
        width: Math.round(820 * root.s)
        height: Math.round(Math.max(ring.height, content.implicitHeight) + 2 * pad)
        readonly property real pad: Math.round(40 * root.s)
        readonly property real radius: Math.round(22 * root.s)

        Image {
            anchors.fill: parent
            source: width > 0 && height > 0 ? T.grad(panel.radius, root.style.from, root.style.to, 100) : ""
            sourceSize: Qt.size(width, height)
        }
        Rectangle {
            anchors { fill: parent; margins: Math.max(1, 1.5 * root.s) }
            radius: panel.radius - Math.max(1, 1.5 * root.s)
            color: "#F7050712"
        }

        // ---- the ring: NPU memory filled so far ----
        Canvas {
            id: ring
            anchors { left: parent.left; leftMargin: panel.pad; verticalCenter: parent.verticalCenter }
            width: Math.round(232 * root.s); height: width
            property real value: root.known ? root.fraction : 0
            Behavior on value { NumberAnimation { duration: 450; easing.type: Easing.OutCubic } }
            onValueChanged: throttle.running = true
            Timer { id: throttle; interval: 50; repeat: false; onTriggered: ring.requestPaint() }
            onPaint: {
                var ctx = getContext("2d");
                ctx.reset();
                var lw = 16 * root.s, c = width / 2, r = c - lw / 2 - 1;
                ctx.lineWidth = lw;
                ctx.lineCap = "round";
                ctx.strokeStyle = "#1FFFFFFF";
                ctx.beginPath(); ctx.arc(c, c, r, 0, 2 * Math.PI); ctx.stroke();
                var v = root.known ? value : 0.25;          // size not known yet: a quiet quarter
                if (v <= 0.002) return;
                var g = ctx.createLinearGradient(0, 0, width, height);
                g.addColorStop(0, root.style.from);
                g.addColorStop(1, root.style.to);
                ctx.strokeStyle = g;
                ctx.globalAlpha = root.known ? 1 : 0.35;
                ctx.beginPath(); ctx.arc(c, c, r, -Math.PI / 2, -Math.PI / 2 + v * 2 * Math.PI); ctx.stroke();
            }
            Component.onCompleted: requestPaint()
            Connections { target: root; function onKnownChanged() { ring.requestPaint() } }

            Column {
                anchors.centerIn: parent
                spacing: 2 * root.s
                Text {
                    anchors.horizontalCenter: parent.horizontalCenter
                    text: root.known ? Math.round(ring.value * 100) + "%"
                        : (root.loading.loadedMB > 0 ? root.gb(root.loading.loadedMB) + " GB" : "—")
                    color: T.ink
                    font.family: "Pretendard"
                    font.pixelSize: (root.known ? 50 : 38) * root.s
                    font.weight: Font.ExtraBold
                }
                Text {
                    anchors.horizontalCenter: parent.horizontalCenter
                    text: S.t("npuMemory", root.lang)
                    color: T.quiet
                    font.family: root.fontFamily
                    font.pixelSize: 14 * root.s
                }
            }
        }

        // ---- words: the wordmark, what is being prepared, the steps, Stop ----
        Column {
            id: content
            anchors { left: ring.right; leftMargin: Math.round(44 * root.s); right: parent.right
                      rightMargin: panel.pad; verticalCenter: parent.verticalCenter }
            spacing: 0

            // the white DEEPX wordmark, untouched, with half its height of clear space below
            Image {
                source: root.resUrl !== "" ? root.resUrl + "deepx-logo.svg" : ""
                height: Math.round(18 * root.s)
                width: Math.round(height * 110 / 28)          // the wordmark's own proportions (110 x 28)
                sourceSize: Qt.size(width * 2, height * 2)
                fillMode: Image.PreserveAspectFit
                smooth: true
                onStatusChanged: if (status === Image.Error && root.resUrl !== "") source = root.resUrl + "deepx-logo-white.png"
            }
            Item { width: 1; height: Math.round(18 * root.s) }
            Text {
                width: parent.width
                text: S.t("loadTitle", root.lang, root.loading.label || "")
                color: T.ink
                font.family: root.headFont
                font.pixelSize: 30 * root.s
                font.weight: Font.ExtraBold
                wrapMode: Text.WordWrap
                maximumLineCount: 2
                elide: Text.ElideRight
            }
            Item { width: 1; height: Math.round(8 * root.s) }
            Text {
                width: parent.width
                text: root.subtitle()
                color: T.quiet
                font.family: root.fontFamily
                font.pixelSize: 16 * root.s
                elide: Text.ElideRight
            }
            Item { width: 1; height: Math.round(22 * root.s) }

            // the steps: done (mint check), now (the category gradient), to come (a ring)
            Repeater {
                model: [
                    { key: "stepStart", at: ["prepare", "boot"] },
                    { key: "stepLoad", at: ["load"] },
                    { key: "stepWarm", at: ["warm"] },
                ]
                Row {
                    id: step
                    readonly property int order: ["prepare", "boot", "load", "warm"].indexOf(root.stage)
                    readonly property int mine: index === 0 ? 1 : index + 1
                    readonly property bool now: modelData.at.indexOf(root.stage) >= 0
                    readonly property bool done: !now && step.order > step.mine
                    height: Math.round(34 * root.s)
                    spacing: Math.round(14 * root.s)
                    Item {
                        width: Math.round(18 * root.s); height: width
                        anchors.verticalCenter: parent.verticalCenter
                        Image {
                            anchors.fill: parent
                            visible: step.now
                            source: step.now && width > 0 ? T.grad(-1, root.style.from, root.style.to, 100) : ""
                            sourceSize: Qt.size(width, height)
                        }
                        Text {
                            anchors.centerIn: parent
                            visible: step.done
                            text: "✓"
                            color: T.ok
                            font.pixelSize: 17 * root.s
                            font.weight: Font.Bold
                        }
                        Rectangle {
                            anchors.fill: parent
                            visible: !step.now && !step.done
                            radius: width / 2
                            color: "transparent"
                            border.width: Math.max(1, 1.5 * root.s)
                            border.color: T.dim
                        }
                    }
                    Text {
                        anchors.verticalCenter: parent.verticalCenter
                        text: S.t(modelData.key, root.lang)
                              + (step.now && modelData.key === "stepLoad" && root.known ? "   " + Math.round(ring.value * 100) + "%" : "")
                        color: step.now ? T.ink : step.done ? "#C9D1DE" : T.dim
                        font.family: root.fontFamily
                        font.pixelSize: 17 * root.s
                        font.weight: step.now ? Font.DemiBold : Font.Normal
                    }
                }
            }
            Item { width: 1; height: Math.round(22 * root.s) }
            ActionPill {
                s: root.s * 1.15
                style: root.style
                fontFamily: root.fontFamily
                text: "■  " + S.t("stop", root.lang)
                primary: false
                onClicked: root.stopRequested(root.loading.itemId)
            }
        }
    }
}
