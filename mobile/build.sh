#!/usr/bin/env bash
# Build using the Android SDK without a Gradle download.
set -euo pipefail
export PATH="$HOME/actuatorlab3d-android/local-tools/usr/bin:$PATH"
cd "$(dirname "$0")"
sdk=${ANDROID_HOME:-"$HOME/actuatorlab3d-android/sdk"}
tools="$sdk/build-tools/35.0.0"
api="$sdk/platforms/android-33/android.jar"
aar="../tmp/opencv-4.12.0.aar"
mkdir -p ../tmp ../bin
if [[ ! -s "$aar" ]]; then
    curl -fL --retry 2 -o "$aar.part" https://repo.maven.apache.org/maven2/org/opencv/opencv/4.12.0/opencv-4.12.0.aar
    mv "$aar.part" "$aar"
fi
echo "f71846a313388d9da667a59be1e921669fcf792d1ba264b3898253ca789bc3f0  $aar" | sha256sum -c -
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir -p "$work"/{classes,assets,dex}
cp ../bin/bench-demo.mp4 "$work/assets/"
cp Apache-2.0.txt "$work/assets/"
printf '%s\n' 'OpenCV 4.12.0 (org.opencv:opencv), https://opencv.org/' 'Apache License 2.0, see Apache-2.0.txt' > "$work/assets/NOTICE.txt"
unzip -q "$aar" classes.jar 'jni/arm64-v8a/*' 'jni/x86_64/*' -d "$work"
mv "$work/jni" "$work/lib"
"$tools/aapt2" compile --dir res -o "$work/res.zip"
"$tools/aapt2" link -I "$api" --manifest AndroidManifest.xml -A "$work/assets" -0 mp4 -o "$work/base.apk" "$work/res.zip"
javac -encoding UTF-8 --release 8 -classpath "$api:$work/classes.jar" -d "$work/classes" src/*.java
jar cf "$work/app.jar" -C "$work/classes" .
"$tools/d8" --min-api 28 --lib "$api" --output "$work/dex" "$work/app.jar" "$work/classes.jar"
(cd "$work"; cp dex/classes.dex .; zip -q base.apk classes.dex -r lib)
"$tools/zipalign" -f 4 "$work/base.apk" "$work/aligned.apk"
key="${ACTUATOR_DEBUG_KEY:-$HOME/.android/actuatorlab-vision-debug.jks}"
if [[ ! -f "$key" ]]; then
    mkdir -p "$(dirname "$key")"
    keytool -genkeypair -keystore "$key" -storepass android -keypass android -alias androiddebugkey -keyalg RSA -keysize 2048 -validity 10000 -dname "CN=Android Debug"
fi
out="../bin/ActuatorLab-CV-debug.apk"
"$tools/apksigner" sign --ks "$key" --ks-pass pass:android --v4-signing-enabled false --out "$out" "$work/aligned.apk"
"$tools/apksigner" verify --verbose "$out"
sha256sum "$out"
