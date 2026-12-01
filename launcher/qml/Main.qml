// DEEPX demo launcher: a normal window (title bar) of 1800x1000 by default, or full screen
// (F11). The header, the 5x4 board of demo cards and the status line. Every size is drawn
// for the 1800x1000 reference canvas and multiplied by s, so the same layout fills a
// 1920x1080 or 2560x1440 screen.
import QtQuick
import QtQuick.Window
import "Theme.js" as T
import "Strings.js" as S

Window {
    id: win
    width: T.refWidth; height: T.refHeight
    minimumWidth: 1280; minimumHeight: 720
    // main.cpp sizes, centres and shows it (in a window or full screen)
    visible: false
    title: "DEEPX " + S.t("title", lang)
    color: T.bg

    readonly property string lang: app.language
    readonly property string fontFamily: S.fonts[lang] || S.fonts.en
    readonly property bool isFullScreen: visibility === Window.FullScreen
    // one unit = one pixel of the reference canvas
    readonly property real s: Math.min(width / T.refWidth, height / T.refHeight)

    function toggleFullScreen() {
        if (isFullScreen) showNormal(); else showFullScreen();
    }

    // ---- background: black with blue light, like the DEEPX brand images ----
    // painted once in C++ at the window's size (image://deepx/background), not by shaders
    Image {
        anchors.fill: parent
        source: width > 0 && height > 0 ? "image://deepx/background" : ""
        sourceSize: Qt.size(width, height)
        asynchronous: true
    }

    Header {
        id: header
        anchors { left: parent.left; right: parent.right; top: parent.top }
        height: 96 * win.s
        s: win.s
        lang: win.lang
        backend: app.backend
        fontFamily: win.fontFamily
        resUrl: app.resUrl
        chipImagePath: app.chipImagePath
        fullscreen: win.isFullScreen
        onLanguagePicked: code => app.language = code
        onBackendPicked: code => app.backend = code
        mics: app.mics
        mic: app.mic
        onMicPicked: id => app.mic = id
        onMicMenuOpening: app.refreshMics()
        onToggleFullScreen: win.toggleFullScreen()
        onQuit: Qt.quit()
        busy: launcher.currentId !== ""
        onStopAll: launcher.stopAll()
    }

    // ---- the board (5x4 from demos.json): each card is a fifth of the width, a quarter of the height ----
    Item {
        id: board
        anchors { left: parent.left; right: parent.right; top: header.bottom; bottom: footer.top
                  leftMargin: 40 * win.s; rightMargin: 40 * win.s; topMargin: 24 * win.s; bottomMargin: 24 * win.s }
        readonly property int columns: demos.columns
        readonly property int rows: demos.rows
        readonly property real gap: 20 * win.s
        readonly property real cellW: (width - (columns - 1) * gap) / columns
        readonly property real cellH: (height - (rows - 1) * gap) / rows

        Repeater {
            model: demos.cards
            DemoCard {
                // whole pixels, so the hairlines and the words stay sharp
                x: Math.round((index % board.columns) * (board.cellW + board.gap))
                y: Math.round(Math.floor(index / board.columns) * (board.cellH + board.gap))
                width: Math.round(board.cellW)
                height: Math.round(board.cellH)
                s: win.s
                entry: modelData
                run: modelData.empty ? undefined : launcher.states[modelData.id]
                failed: !modelData.empty && launcher.errorId === modelData.id
                lang: win.lang
                fontFamily: win.fontFamily
                busyCategories: launcher.busyCategories
                onActionRequested: (itemId, actionId, label) => launcher.launch(itemId, actionId, label)
                onStopRequested: itemId => launcher.stop(itemId)
            }
        }

        // the demo list could not be read: say where and why
        ErrorPanel {
            visible: demos.error !== ""
            anchors.centerIn: parent
            width: Math.min(parent.width, 1200 * win.s)
            s: win.s
            fontFamily: win.fontFamily
            title: S.t("configError", win.lang)
            body: demos.error
            closable: false
        }

        // an app that ended before it was ready: the end of its log, until Close
        ErrorPanel {
            visible: launcher.errorId !== ""
            anchors { horizontalCenter: parent.horizontalCenter; bottom: parent.bottom }
            width: Math.min(parent.width, 1200 * win.s)
            s: win.s
            fontFamily: win.fontFamily
            title: S.t(launcher.errorKind === "npuBusy" ? "notStarted" : "failed", win.lang, launcher.errorLabel)
            // the NPU stayed busy: a plain message, not setup_partition.sh's lines
            body: launcher.errorKind === "npuBusy" ? S.t("npuBusy", win.lang) : launcher.errorLog
            closeText: S.t("close", win.lang)
            onClosed: launcher.clearError()
        }
    }

    // ---- a Gen AI demo loading its model onto the NPU: the board dims, the panel shows how far ----
    function categoryOf(id) {
        var cards = demos.cards;
        for (var i = 0; i < cards.length; ++i)
            if (cards[i].id === id) return cards[i].category;
        return "genai";
    }
    LoadingPanel {
        anchors { left: parent.left; right: parent.right; top: header.bottom; bottom: footer.top }
        s: win.s
        lang: win.lang
        fontFamily: win.fontFamily
        resUrl: app.resUrl
        loading: loadMonitor.loading
        phase: loadMonitor.loading.active && launcher.states[loadMonitor.loading.itemId]
               ? launcher.states[loadMonitor.loading.itemId].phase : ""
        style: T.style(win.categoryOf(loadMonitor.loading.itemId))
        onStopRequested: itemId => launcher.stop(itemId)
    }

    // what the status line says: the app the launcher follows, else the invitation
    readonly property var current: launcher.currentId !== "" ? launcher.states[launcher.currentId] : undefined

    // ---- status line ----
    Item {
        id: footer
        anchors { left: parent.left; right: parent.right; bottom: parent.bottom }
        height: 56 * win.s
        Rectangle { anchors { left: parent.left; right: parent.right; top: parent.top } height: 1; color: T.hairline }
        Row {
            anchors { left: parent.left; leftMargin: 40 * win.s; verticalCenter: parent.verticalCenter }
            spacing: 12 * win.s
            Rectangle {
                width: 9 * win.s; height: width; radius: width / 2
                anchors.verticalCenter: parent.verticalCenter
                color: !win.current ? T.blue : win.current.phase === "running" ? T.ok : T.busy
            }
            Text {
                anchors.verticalCenter: parent.verticalCenter
                text: !win.current ? S.t("statusIdle", win.lang)
                    : win.current.phase === "waiting" ? S.t("statusWaiting", win.lang, win.current.label)
                    : win.current.phase === "preparing" ? S.t("statusPreparing", win.lang, win.current.label)
                    : win.current.phase === "starting" ? S.t("statusStarting", win.lang, win.current.label)
                    : win.current.phase === "running" ? S.t("statusRunning", win.lang, win.current.label)
                    : S.t("statusStopping", win.lang, win.current.label)
                color: "#C9D1DE"
                font.family: win.fontFamily
                font.pixelSize: 16 * win.s
            }
        }
        Text {
            anchors { right: parent.right; rightMargin: 40 * win.s; verticalCenter: parent.verticalCenter }
            // the NPU partition now (exclusive, or a split during a vision + LLM demo), then the keys
            text: (launcher.npuMode !== "" ? S.t("npu", win.lang) + ": " + launcher.npuMode + "   ·   " : "")
                  + S.t(win.isFullScreen ? "keysFullscreen" : "keysWindowed", win.lang)
            color: T.dim
            font.family: win.fontFamily
            font.pixelSize: 13 * win.s
        }
    }

    Shortcut { sequence: "F11"; onActivated: win.toggleFullScreen() }
    Shortcut { sequence: "Esc"; enabled: win.isFullScreen; onActivated: win.showNormal() }
    Shortcut { sequence: "Ctrl+Q"; onActivated: Qt.quit() }
    Shortcut { sequence: "Ctrl+Shift+S"; onActivated: launcher.stopAll() }   // the staff's Stop All
}
