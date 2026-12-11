/* Minimal local fallback when Python AV is unavailable. Decode AAC float planar
   samples and retain their original presentation times. Build against system libav. */
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static int emit(AVCodecContext *decoder, AVFrame *f, AVRational timebase) {
    int status;
    while ((status = avcodec_receive_frame(decoder, f)) >= 0) {
        if (f->format != AV_SAMPLE_FMT_FLTP || f->ch_layout.nb_channels < 1 ||
            f->best_effort_timestamp == AV_NOPTS_VALUE) return -1;
        double time = f->best_effort_timestamp * av_q2d(timebase);
        uint32_t rate = f->sample_rate, count = f->nb_samples;
        if (fwrite(&time,8,1,stdout)!=1 || fwrite(&rate,4,1,stdout)!=1 ||
            fwrite(&count,4,1,stdout)!=1) return -1;
        float *mono = calloc(count,sizeof(float));
        if (!mono) return -1;
        for (int c=0;c<f->ch_layout.nb_channels;++c) {
            float *samples = (float *)f->extended_data[c];
            for (size_t j=0;j<count;++j) mono[j] += samples[j]/f->ch_layout.nb_channels;
        }
        size_t written = fwrite(mono,sizeof(float),count,stdout);
        free(mono);
        if (written != count) return -1;
        av_frame_unref(f);
    }
    return status == AVERROR(EAGAIN) || status == AVERROR_EOF ? 0 : -1;
}

int main(int argc, char **argv) {
    AVFormatContext *fmt = NULL;
    const AVCodec *codec = NULL;
    if (argc != 2 || avformat_open_input(&fmt,argv[1],NULL,NULL)<0 ||
        avformat_find_stream_info(fmt,NULL)<0) return 1;
    int index=av_find_best_stream(fmt,AVMEDIA_TYPE_AUDIO,-1,-1,&codec,0);
    if (index<0 || !codec) return 1;
    AVStream *stream=fmt->streams[index];
    AVCodecContext *dec=avcodec_alloc_context3(codec);
    if (!dec || avcodec_parameters_to_context(dec,stream->codecpar)<0 ||
        avcodec_open2(dec,codec,NULL)<0) return 1;
    dec->pkt_timebase=stream->time_base;
    AVFrame *f=av_frame_alloc();
    AVPacket *pkt=av_packet_alloc();
    if (!f || !pkt) return 1;
    int status;
    while ((status=av_read_frame(fmt,pkt))>=0) {
        if (pkt->stream_index==index && (avcodec_send_packet(dec,pkt)<0 ||
            emit(dec,f,stream->time_base)<0)) return 1;
        av_packet_unref(pkt);
    }
    if (status!=AVERROR_EOF || avcodec_send_packet(dec,NULL)<0 ||
        emit(dec,f,stream->time_base)<0) return 1;
    av_frame_free(&f);
    av_packet_free(&pkt);
    avcodec_free_context(&dec);
    avformat_close_input(&fmt);
    return 0;
}
