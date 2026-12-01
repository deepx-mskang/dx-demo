// One slot of the board. The thumbnail fills the card and its middle, where the subject is,
// stays clear: the category and the name sit on a small plate at the top left (the description
// joins them while the mouse is over the card), the action buttons at the bottom left, and a
// light tint in the category's colour lies on the top and bottom edges only. The category
// shows in the frame (Vision AI: cyan, Generative AI: violet, Tool: green) and the label. A
// card with one action starts it from anywhere on the card. An empty slot shows Coming Soon.
//
// No shader effects and no animations: the thumbnail is drawn once in C++ (image://deepx/thumb)
// and a hover or a state change repaints this card once, so the launcher stays off the CPU.
import QtQuick
import "Theme.js" as T
import "Strings.js" as S

Item {
    id: card
    property real s: 1
    property var entry: ({ empty: true })   // one of demos.cards
    property var run: undefined             // launcher.states[entry.id]: { phase, action, label }
    property bool failed: false             // the last launch of this card ended before it was ready
    property string lang: "en"
    property string fontFamily: ""
    property var busyCategories: []          // launcher.busyCategories: what runs now
    signal actionRequested(string itemId, string actionId, string label)
    signal stopRequested(string itemId)

    readonly property bool placeholder: !entry || entry.empty === true
    readonly property var style: T.style(placeholder ? "" : entry.category)
    readonly property bool installed: !placeholder && entry.installed === true
    // a demo still to come (no actions yet): its picture and words in full, "Coming soon" for buttons
    readonly property bool upcoming: !placeholder && entry.upcoming === true
    readonly property var actions: placeholder ? [] : entry.actions
    readonly property bool single: actions.length === 1
    readonly property string phase: run ? run.phase : "idle"
    readonly property bool idle: phase === "idle"
    // "avoid": a demo of one of those categories runs (the performance monitor during Gen AI)
    readonly property bool blocked: !placeholder && (entry.avoid || []).some(c => busyCategories.indexOf(c) >= 0)
    readonly property bool hot: installed && idle && hover.hovered
    readonly property bool lit: hot || phase === "running" || phase === "starting" || phase === "preparing"
    readonly property real radius: Math.round(12 * s)
    readonly property real pad: Math.round(12 * s)

    function labelOf(a) {
        const l = S.pick(a.label, lang);
        return l !== "" ? l : "▶  " + S.t("start", lang);
    }
    function actionLabel(id) {
        for (let i = 0; i < actions.length; i++)
            if (actions[i].id === id) return single ? "" : labelOf(actions[i]);
        return "";
    }
    function trigger(a) {
        if (!a.installed || ((!idle || blocked) && a.kind === "launch"))
            return;
        actionRequested(entry.id, a.id, S.pick(entry.title, lang) + (single ? "" : " · " + labelOf(a)));
    }

    HoverHandler { id: hover }

    // the frame: a hairline in the category's colour; the category gradient on hover and while
    // this card's app starts or runs; red when it failed to start
    Rectangle {
        anchors.fill: parent
        radius: card.radius
        visible: !card.lit || card.failed
        color: card.failed ? T.error : card.placeholder ? "#1FFFFFFF" : card.style.edge
    }
    Image {   // painted antialiased in C++: smooth corners
        anchors.fill: parent
        visible: card.lit && !card.failed
        source: !card.placeholder && width > 0 ? T.grad(card.radius, card.style.from, card.style.to, 100) : ""
        sourceSize: Qt.size(width, height)
    }

    // the thumbnail inside the frame line, rounded in C++
    Item {
        id: thumb
        anchors.fill: parent
        anchors.margins: Math.max(1, Math.round(1.5 * card.s))
        readonly property int radius: Math.max(0, card.radius - anchors.margins)

        Rectangle { anchors.fill: parent; radius: thumb.radius; color: T.bg }
        Image {
            anchors.fill: parent
            readonly property string path: card.placeholder ? demos.placeholderImage : card.entry.imagePath
            source: path !== "" && width > 0 && height > 0
                    ? "image://deepx/thumb/" + thumb.radius + "/" + encodeURIComponent(path) : ""
            sourceSize: Qt.size(width, height)
            asynchronous: true
            opacity: card.placeholder ? 0.45 : card.installed || card.upcoming ? 1 : 0.35
        }
        // a light tint at the top and the foot edges only, under the name and the buttons; the
        // middle of the picture (26 % to 70 % of the height), where its subject is, stays clear
        Rectangle {
            id: fade
            readonly property color tint: card.placeholder ? "#050A14" : card.style.fade
            anchors.fill: parent
            radius: thumb.radius
            gradient: Gradient {
                GradientStop { position: 0.0; color: Qt.rgba(fade.tint.r, fade.tint.g, fade.tint.b, 0.84) }
                GradientStop { position: 0.26; color: "transparent" }
                GradientStop { position: 0.7; color: "transparent" }
                GradientStop { position: 1.0; color: Qt.rgba(fade.tint.r, fade.tint.g, fade.tint.b, 0.92) }
            }
        }
    }

    // a card with one action starts it from anywhere (the buttons above it take their own clicks)
    TapHandler {
        enabled: card.single && card.installed && card.idle
        onTapped: card.trigger(card.actions[0])
    }

    // top left: the category, the name and, while the mouse is over the card, the description,
    // on one plate only as large as its words. A board without the app installed says so here
    // all the time; an empty slot shows its line all the time too.
    Rectangle {
        id: plate
        readonly property real inset: Math.round(9 * card.s)
        readonly property real room: card.width - 2 * card.pad - 2 * inset
        readonly property bool showDesc: card.placeholder || (!card.installed && !card.upcoming) || hover.hovered
        x: card.pad; y: card.pad
        width: Math.min(card.width - 2 * card.pad, words.implicitWidth + 2 * inset)
        height: words.implicitHeight + Math.round(12 * card.s)
        radius: Math.round(8 * card.s)
        color: T.plate
        Column {
            id: words
            x: plate.inset
            anchors.verticalCenter: parent.verticalCenter
            spacing: Math.round(1 * card.s)
            Text {
                visible: !card.placeholder
                width: Math.min(implicitWidth, plate.room)
                text: card.placeholder ? "" : S.t("category." + card.entry.category, card.lang)
                color: card.style.chip
                font.family: card.fontFamily
                font.pixelSize: 11 * card.s
                font.weight: Font.DemiBold
                elide: Text.ElideRight
            }
            Text {
                id: nameText
                width: Math.min(implicitWidth, plate.room)
                text: card.placeholder ? S.t("comingSoon", card.lang) : S.pick(card.entry.title, card.lang)
                color: card.placeholder ? "#D9E1EC" : card.installed || card.upcoming ? T.ink : T.quiet
                font.family: card.fontFamily
                font.pixelSize: 16 * card.s
                font.weight: Font.Bold
                elide: Text.ElideRight
            }
            Text {
                id: descText
                width: Math.min(implicitWidth, plate.room)
                visible: plate.showDesc && text !== ""
                topPadding: Math.round(2 * card.s)
                text: card.placeholder ? S.t("comingSoonDesc", card.lang)
                    : !card.installed && !card.upcoming ? S.t("notInstalled", card.lang)
                    : S.pick(card.entry.desc, card.lang)
                color: card.installed || card.upcoming || card.placeholder ? "#C3CAD7" : T.dim
                font.family: card.fontFamily
                font.pixelSize: 12 * card.s
                elide: Text.ElideRight
            }
        }
    }

    // bottom left: the actions, or what the app is doing
    Column {
        id: foot
        anchors { left: parent.left; right: parent.right; bottom: parent.bottom
                  leftMargin: card.pad; rightMargin: card.pad; bottomMargin: card.pad }
        spacing: Math.round(6 * card.s)

        // a demo still to come: a quiet label where its buttons will be
        Rectangle {
            visible: card.upcoming
            height: Math.round(26 * card.s)
            width: soon.implicitWidth + Math.round(24 * card.s)
            radius: height / 2
            color: T.plate
            border.color: card.style.chipEdge
            Text {
                id: soon
                anchors.centerIn: parent
                text: S.t("upcoming", card.lang)
                color: card.style.chip
                font.family: card.fontFamily
                font.pixelSize: 12 * card.s
                font.weight: Font.DemiBold
            }
        }
        // idle: the actions
        Row {
            visible: card.installed && card.idle
            spacing: Math.round(6 * card.s)
            Repeater {
                model: card.actions
                ActionPill {
                    s: card.s
                    style: card.style
                    fontFamily: card.fontFamily
                    text: card.labelOf(modelData)
                    primary: modelData.kind === "launch"
                    available: modelData.installed && !(card.blocked && modelData.kind === "launch")
                    onClicked: card.trigger(modelData)
                }
            }
        }
        // why its Start is off: what it avoids is running
        Text {
            visible: card.installed && card.idle && card.blocked
            text: S.t("notDuringGenAI", card.lang)
            color: "#C3CAD7"
            font.family: card.fontFamily
            font.pixelSize: 11.5 * card.s
        }
        // starting, running, stopping: a lamp, what it is doing, and Stop when the item has one
        Row {
            visible: !card.idle
            spacing: Math.round(6 * card.s)
            Rectangle {
                height: Math.round(28 * card.s)
                width: stateText.implicitWidth + Math.round(30 * card.s)
                radius: height / 2
                color: T.plate
                Rectangle {
                    x: Math.round(11 * card.s)
                    anchors.verticalCenter: parent.verticalCenter
                    width: Math.round(8 * card.s); height: width; radius: width / 2
                    color: card.phase === "running" ? T.ok : T.busy
                }
                Text {
                    id: stateText
                    x: Math.round(24 * card.s)
                    anchors.verticalCenter: parent.verticalCenter
                    readonly property string which: card.run ? card.actionLabel(card.run.action) : ""
                    text: S.t(card.phase, card.lang) + (which !== "" ? "  ·  " + which : "")
                    color: T.ink
                    font.family: card.fontFamily
                    font.pixelSize: 12.5 * card.s
                    font.weight: Font.DemiBold
                }
            }
            ActionPill {
                // also while it waits for the NPU or is being prepared (that cancels it), and for an
                // item without a stop script (the launcher ends its session)
                visible: ["waiting", "preparing", "starting", "running"].indexOf(card.phase) >= 0 && !card.placeholder
                s: card.s
                style: card.style
                fontFamily: card.fontFamily
                text: "■  " + S.t("stop", card.lang)
                primary: false
                onClicked: card.stopRequested(card.entry.id)
            }
        }
    }
}
