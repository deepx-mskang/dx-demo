// A red panel over the board: what went wrong and the lines that say why, until Close.
import QtQuick
import "Theme.js" as T

Rectangle {
    id: panel
    property real s: 1
    property string fontFamily: ""
    property string title: ""
    property string body: ""
    property string closeText: "Close"
    property bool closable: true
    signal closed()

    height: col.implicitHeight + 40 * s
    radius: 16 * s
    color: "#F20B0410"
    border.color: T.error
    border.width: Math.max(1, 1.5 * s)

    Column {
        id: col
        anchors { left: parent.left; right: parent.right; top: parent.top; margins: 20 * panel.s; rightMargin: 120 * panel.s }
        spacing: 10 * panel.s
        Text {
            width: parent.width
            text: panel.title
            color: "#FF5C9E"
            font.family: panel.fontFamily
            font.pixelSize: 18 * panel.s
            font.weight: Font.DemiBold
            wrapMode: Text.WordWrap
        }
        Text {
            width: parent.width
            visible: text !== ""
            text: panel.body
            color: "#E5E7EB"
            font.family: "DejaVu Sans Mono"
            font.pixelSize: 13 * panel.s
            wrapMode: Text.WrapAnywhere
            maximumLineCount: 10
            elide: Text.ElideRight
        }
    }
    Rectangle {
        visible: panel.closable
        anchors { right: parent.right; top: parent.top; margins: 16 * panel.s }
        width: closeLabel.implicitWidth + 32 * panel.s
        height: 34 * panel.s
        radius: height / 2
        color: closeArea.containsMouse ? "#F0358A" : T.error
        Text { id: closeLabel; anchors.centerIn: parent; text: panel.closeText; color: "white"; font.family: panel.fontFamily; font.pixelSize: 14 * panel.s; font.weight: Font.DemiBold }
        MouseArea { id: closeArea; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor; onClicked: panel.closed() }
    }
}
