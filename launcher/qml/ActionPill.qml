// One action on a card: a launch is filled with the card's category gradient, a command
// (Close, Stop, Kill All) is an outline. Greyed out when its script is not on this board.
import QtQuick
import "Theme.js" as T

Item {
    id: pill
    property real s: 1
    property string text: ""
    property string fontFamily: ""
    property var style: T.style("vision")
    property bool primary: true
    property bool available: true
    signal clicked()

    implicitHeight: Math.round(28 * s)
    implicitWidth: Math.round(label.implicitWidth + 24 * s)
    width: implicitWidth
    height: implicitHeight
    opacity: available ? 1 : 0.35

    // the category gradient, painted antialiased in C++ at this size (smooth round ends)
    Image {
        anchors.fill: parent
        visible: pill.primary
        source: pill.primary && width > 0 ? T.grad(-1, pill.style.from, pill.style.to, 45) : ""
        sourceSize: Qt.size(width, height)
    }
    // the outline of a command, and the hover and press light of both
    Rectangle {
        anchors.fill: parent
        radius: height / 2
        color: area.pressed ? "#40000000" : area.containsMouse ? "#2EFFFFFF" : pill.primary ? "transparent" : "#99020308"
        border.width: pill.primary ? 0 : 1
        border.color: area.containsMouse ? "#D9FFFFFF" : "#73FFFFFF"
    }
    Text {
        id: label
        anchors.centerIn: parent
        text: pill.text
        color: "white"
        font.family: pill.fontFamily
        font.pixelSize: 12.5 * pill.s
        font.weight: Font.DemiBold
    }
    MouseArea {
        id: area
        anchors.fill: parent
        hoverEnabled: true
        enabled: pill.available
        cursorShape: Qt.PointingHandCursor
        onClicked: pill.clicked()
    }
}
