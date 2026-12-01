// dx_brand_qt.hpp - the DEEPX brand for Qt5 demo UIs (header only).
//
//   #include "<dx-demos>/assets/brand/dx_brand_qt.hpp"
//
//   dxbrand::qt::applyFont(app);            in main(), after QApplication: Pretendard as the app font
//   dxbrand::qt::font(14, QFont::Bold)      a Pretendard font at a pixel size
//   dxbrand::qt::logo(32)                   the official white DEEPX wordmark, 32 px tall, aspect kept
//   dxbrand::qt::kBlue ...                  brand colours (QColor)
//
// Rules and colour roles: BRAND.md next to this file.
#pragma once

#include <QApplication>
#include <QColor>
#include <QDir>
#include <QFile>
#include <QFont>
#include <QFontDatabase>
#include <QImage>
#include <QPixmap>
#include <QString>

namespace dxbrand {
namespace qt {

// blue family
const QColor kBlueLight(0xB1, 0xF7, 0xFC);
const QColor kCyan(0x00, 0xD7, 0xF4);
const QColor kBlue(0x29, 0x49, 0xFF);        // primary
const QColor kBlueDeep(0x13, 0x32, 0xA5);
// violet family
const QColor kVioletLight(0xE1, 0xC3, 0xF4);
const QColor kVioletMid(0xC7, 0x6F, 0xDD);
const QColor kViolet(0xC5, 0x00, 0xF3);
const QColor kVioletDeep(0x86, 0x05, 0xA5);
// warm family
const QColor kYellow(0xFB, 0xCD, 0x06);
const QColor kOrange(0xFF, 0x73, 0x00);
const QColor kPink(0xDB, 0x0F, 0x71);
const QColor kWine(0x82, 0x0C, 0x4A);
// green family
const QColor kMintLight(0x80, 0xFA, 0xCF);
const QColor kMint(0x00, 0xF5, 0xA0);
const QColor kGreen(0x00, 0xB8, 0x78);
const QColor kGreenDeep(0x00, 0x7B, 0x50);
// roles
const QColor kAccent = kBlue;
const QColor kAccentDark = kBlueDeep;
const QColor kHighlight = kCyan;
const QColor kOk = kGreen;
const QColor kWarn = kOrange;
const QColor kCaution = kYellow;
const QColor kError = kPink;
const QColor kBlack(0x04, 0x08, 0x1D);       // dark end of the main gradient

inline QString brandDir()
{
    const QByteArray d = qgetenv("DX_BRAND_DIR");
    return d.isEmpty() ? QDir::homePath() + "/dx-demos/assets/brand" : QString::fromLocal8Bit(d);
}

// "Pretendard", registered from the installed fonts or the launcher's copy if fontconfig lacks it
inline QString family()
{
    static QString name;
    if (!name.isEmpty()) {
        return name;
    }
    name = "Pretendard";
    if (!QFontDatabase().families().contains(name)) {
        for (const QString& dir : {QDir::homePath() + "/.local/share/fonts/Pretendard", QDir::homePath() + "/dx-launcher/assets/fonts"}) {
            for (const char* w : {"Regular", "Medium", "SemiBold", "Bold", "ExtraBold"}) {
                const QString f = dir + "/Pretendard-" + w + ".otf";
                if (QFile::exists(f)) {
                    QFontDatabase::addApplicationFont(f);
                }
            }
        }
    }
    return name;
}

inline QFont font(int pixelSize, int weight = QFont::Normal)
{
    QFont f(family());
    f.setPixelSize(pixelSize);
    f.setWeight(weight);
    f.setStyleStrategy(QFont::PreferAntialias);
    return f;
}

// Pretendard for every widget and every QPainter that starts from the default font.
// Japanese and Chinese glyphs fall back to Noto Sans CJK through fontconfig.
inline void applyFont(QApplication& app)
{
    QFont f = app.font();
    f.setFamily(family());
    app.setFont(f);
}

// The official wordmark ("white" for dark backgrounds, "blue" / "black" for light ones),
// scaled to height px with its proportions kept, never below the 16 px minimum.
// Keep at least 0.5x its height clear around it.
inline QImage logo(int height, const QString& variant = "white")
{
    QImage src(brandDir() + "/deepx-logo-" + variant + ".png");
    if (src.isNull()) {
        return {};
    }
    return src.scaledToHeight(qMax(16, height), Qt::SmoothTransformation);
}

}  // namespace qt
}  // namespace dxbrand
